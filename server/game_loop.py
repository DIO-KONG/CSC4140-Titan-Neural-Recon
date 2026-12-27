"""Config-driven, pluggable closed-loop gameplay state machine (`server/game_loop.py`).

Implements `docs/protocol.md` v0.2 `game_state` contract without coupling to any single
hardcoded game theme or blocking the GPU inference thread:
  - Loads level gameplay rules, thresholds, beacon labels, and dynamic stage prompts from
    any `assets/first_frames/level_*.yaml` (or clean defaults).
  - Consumes real `LingBot-Map 2.0` `map_update` telemetry (`explored_ratio`, `collision_risk`,
    `pose_map_c2w`) for soft-collision shield damage with invulnerability cooldown and spatial
    exploration scoring.
  - Handles active `ability = "radar_pulse"` scans with cooldown, optional pluggable VLM referee
    callback, spatial-novelty beacon capture, automatic `stage_prompts` world evolution,
    win/loss settlement, post-win `free_roam`, and `< 1 ms` reset.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable

import yaml


@dataclass
class GameLoopConfig:
    session_id: str = "default_mission"
    title: str = "Titan Neural Recon"
    hp_max: int = 100
    time_limit_s: float = 180.0
    collision_risk_threshold: float = 0.56
    damage_per_hit: int = 12
    damage_cooldown_s: float = 1.2
    artifacts_total: int = 3
    scan_cooldown_s: float = 3.0
    exploration_thresholds: tuple[float, ...] = (0.18, 0.36, 0.55)
    min_travel_per_beacon: float = 0.45
    treasure_capture_radius: float = 0.8
    treasure_hint_radius: float = 3.3
    # Optional offsets in the initial map camera frame, in map units.
    # Keep empty for the default exploration/VLM capture flow.
    # Small offline example: ((0.5, 0.0, 2.8), (-1.2, 0.0, 5.2), (1.0, 0.0, 7.0))
    treasure_offsets: tuple[tuple[float, float, float], ...] = ()
    stage_prompts: tuple[str, ...] = (
        "Golden dust storm rises across the valley as ancient monolith runes glow intensely.",
        "Twilight deepens and radiant cyan energy beams arc across the horizon.",
    )
    beacon_labels: tuple[str, ...] = (
        "Anomaly Signal Alpha",
        "Resonance Core Beta",
        "Horizon Relay Gamma",
    )

    @classmethod
    def from_yaml(cls, path: Path) -> "GameLoopConfig":
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        gp = raw.get("gameplay") or {}
        thresholds = gp.get("exploration_thresholds") or [0.18, 0.36, 0.55]
        stage_prompts = raw.get("stage_prompts") or list(cls.stage_prompts)
        beacon_labels = gp.get("beacon_labels") or list(cls.beacon_labels)
        raw_offsets = gp.get("treasure_offsets")
        offsets = cls.treasure_offsets
        if isinstance(raw_offsets, list):
            try:
                parsed = tuple(tuple(float(v) for v in p) for p in raw_offsets)
                if all(len(p) == 3 and all(math.isfinite(v) for v in p) for p in parsed):
                    offsets = parsed
            except (TypeError, ValueError):
                pass
        capture_radius = max(0.05, float(gp.get("treasure_capture_radius", 0.8)))
        return cls(
            session_id=str(raw.get("session_id", path.stem)),
            title=str(raw.get("title", path.stem)),
            hp_max=max(1, int(gp.get("hp_max", 100))),
            time_limit_s=max(10.0, float(gp.get("time_limit_s", 180.0))),
            collision_risk_threshold=float(gp.get("collision_risk_threshold", 0.56)),
            damage_per_hit=max(1, int(gp.get("damage_per_hit", 12))),
            damage_cooldown_s=max(0.1, float(gp.get("damage_cooldown_s", 1.2))),
            artifacts_total=max(1, int(gp.get("artifacts_total", 3))),
            scan_cooldown_s=max(0.2, float(gp.get("scan_cooldown_s", 3.0))),
            exploration_thresholds=tuple(float(x) for x in thresholds),
            min_travel_per_beacon=float(gp.get("min_travel_per_beacon", 0.45)),
            treasure_capture_radius=capture_radius,
            treasure_hint_radius=max(capture_radius, float(gp.get("treasure_hint_radius", 3.3))),
            treasure_offsets=offsets,
            stage_prompts=tuple(str(x) for x in stage_prompts),
            beacon_labels=tuple(str(x) for x in beacon_labels),
        )


@dataclass
class AbilityOutcome:
    state: dict[str, Any]
    triggered_prompt: str | None = None
    captured: bool = False
    on_cooldown: bool = False


# Optional pluggable VLM judge signature: (target_label: str) -> (matched: bool, confidence: float)
VLMJudgeFn = Callable[[str], tuple[bool, float]]


class GameLoopManager:
    """Thread-safe closed-loop gameplay state machine."""

    def __init__(
        self,
        cfg: GameLoopConfig | None = None,
        vlm_judge: VLMJudgeFn | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cfg = cfg or GameLoopConfig()
        self._vlm_judge = vlm_judge
        self._clock = clock
        self._lock = threading.Lock()
        self._reset_unlocked(self._clock())

    def _reset_unlocked(self, now: float) -> None:
        self.status: str = "playing"
        self.hp: int = self.cfg.hp_max
        self.score: int = 0
        self.artifacts_found: int = 0
        self.explored_ratio: float = 0.0
        self.max_explored_ratio: float = 0.0
        self.stage_idx: int = 0
        self.free_roam: bool = False
        self.active_event: str = f"MISSION ONLINE — {self.cfg.title.upper()}"
        self.vlm_label: str = ""
        self.vlm_confidence: float = 0.0
        self._started_at: float = now
        self._last_damage_at: float = -1e9
        self._last_scan_at: float = -1e9
        self._last_pose_xyz: tuple[float, float, float] | None = None
        self._treasure_positions: list[tuple[float, float, float]] = []
        self._captured_targets: set[int] = set()
        self._last_beacon_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._travel_since_beacon: float = 0.0
        self._total_travel: float = 0.0
        self._exploration_bonus_score: int = 0
        self._beacon_score: int = 0
        self._clear_bonus_score: int = 0

    def reconfigure(self, cfg: GameLoopConfig) -> dict[str, Any]:
        with self._lock:
            self.cfg = cfg
            self._reset_unlocked(self._clock())
            return self._snapshot_unlocked(self._clock())

    def reset(self, now: float | None = None) -> dict[str, Any]:
        with self._lock:
            t = self._clock() if now is None else now
            self._reset_unlocked(t)
            return self._snapshot_unlocked(t)

    def _time_remaining_unlocked(self, now: float) -> float:
        if self.free_roam:
            return self.cfg.time_limit_s
        elapsed = max(0.0, now - self._started_at)
        return max(0.0, self.cfg.time_limit_s - elapsed)

    def _scan_cooldown_unlocked(self, now: float) -> float:
        rem = self.cfg.scan_cooldown_s - (now - self._last_scan_at)
        return max(0.0, rem)

    def _next_beacon_label_unlocked(self) -> str:
        idx = min(self.artifacts_found, max(0, len(self.cfg.beacon_labels) - 1))
        if self.cfg.beacon_labels:
            return self.cfg.beacon_labels[idx]
        return f"Signal Beacon #{self.artifacts_found + 1}"

    def _next_explore_threshold_unlocked(self) -> float:
        if not self.cfg.exploration_thresholds:
            return 0.15 * (self.artifacts_found + 1)
        idx = min(self.artifacts_found, len(self.cfg.exploration_thresholds) - 1)
        return self.cfg.exploration_thresholds[idx]

    def _nearest_treasure_unlocked(self) -> tuple[int, float] | None:
        if self._last_pose_xyz is None or not self._treasure_positions:
            return None
        candidates = ((i, math.dist(self._last_pose_xyz, p)) for i, p in enumerate(self._treasure_positions) if i not in self._captured_targets)
        return min(candidates, key=lambda item: item[1], default=None)

    def _snapshot_unlocked(self, now: float) -> dict[str, Any]:
        self.score = self._beacon_score + self._exploration_bonus_score + self._clear_bonus_score
        nearest = self._nearest_treasure_unlocked() if self.status == "playing" and not self.free_roam else None
        return {
            "type": "game_state",
            "status": self.status,
            "hp": int(self.hp),
            "hp_max": int(self.cfg.hp_max),
            "score": int(self.score),
            "artifacts_found": int(self.artifacts_found),
            "artifacts_total": int(self.cfg.artifacts_total),
            "treasure_distance": round(nearest[1], 4) if nearest else None,
            "treasure_capture_radius": self.cfg.treasure_capture_radius,
            "treasure_hint_radius": self.cfg.treasure_hint_radius,
            "explored_ratio": round(float(self.max_explored_ratio), 4),
            "time_remaining_s": round(self._time_remaining_unlocked(now), 2),
            "scan_cooldown_s": round(self._scan_cooldown_unlocked(now), 2),
            "active_event": self.active_event,
            "vlm_label": self.vlm_label,
            "vlm_confidence": round(float(self.vlm_confidence), 3),
            "stage_idx": int(self.stage_idx),
            "free_roam": bool(self.free_roam),
            "session_id": self.cfg.session_id,
            "server_ts_ms": int(time.time() * 1000),
        }

    def snapshot(self, now: float | None = None) -> dict[str, Any]:
        with self._lock:
            t = self._clock() if now is None else now
            return self._snapshot_unlocked(t)

    def tick(self, now: float | None = None) -> tuple[dict[str, Any], bool]:
        """Advance countdown timer. Returns `(state_dict, state_changed)`."""
        with self._lock:
            t = self._clock() if now is None else now
            changed = False
            if self.status == "playing" and not self.free_roam:
                if self._time_remaining_unlocked(t) <= 0.0:
                    self.status = "lost"
                    self.active_event = "TIME EXPIRED — EXTRACTION WINDOW CLOSED"
                    changed = True
            return self._snapshot_unlocked(t), changed

    def on_map_update(
        self,
        *,
        explored_ratio: float,
        collision_risk: float,
        nearest_obstacle_dist: float = 8.0,
        pose_map_c2w: list[list[float]] | None = None,
        now: float | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Ingest live 3D map telemetry for exploration scoring & soft-collision shield damage."""
        with self._lock:
            t = self._clock() if now is None else now
            changed = False

            exp = min(1.0, max(0.0, float(explored_ratio)))
            self.explored_ratio = exp
            if exp > self.max_explored_ratio:
                self.max_explored_ratio = exp
                new_bonus = int(round(self.max_explored_ratio * 500.0))
                if new_bonus != self._exploration_bonus_score:
                    self._exploration_bonus_score = new_bonus
                    changed = True

            # Track camera displacement in LingBot-Map world space for spatial-novelty scan gating
            if isinstance(pose_map_c2w, list) and len(pose_map_c2w) >= 3:
                try:
                    cur = (
                        float(pose_map_c2w[0][3]),
                        float(pose_map_c2w[1][3]),
                        float(pose_map_c2w[2][3]),
                    )
                    if all(math.isfinite(v) for v in cur):
                        if self._last_pose_xyz is not None:
                            step = math.dist(cur, self._last_pose_xyz)
                            # Ignore scale reset jumps > 4.0 units
                            if 0.0 < step < 4.0:
                                self._travel_since_beacon += step
                                self._total_travel += step
                        self._last_pose_xyz = cur
                        if not self._treasure_positions and len(self.cfg.treasure_offsets) >= self.cfg.artifacts_total:
                            rotation = [[float(pose_map_c2w[r][c]) for c in range(3)] for r in range(3)]
                            if all(math.isfinite(v) for row in rotation for v in row):
                                self._treasure_positions = [tuple(cur[r] + sum(rotation[r][c] * offset[c] for c in range(3)) for r in range(3)) for offset in self.cfg.treasure_offsets[:self.cfg.artifacts_total]]
                except (IndexError, TypeError, ValueError):
                    pass

            if self.status == "playing" and not self.free_roam:
                if self._time_remaining_unlocked(t) <= 0.0:
                    self.status = "lost"
                    self.active_event = "TIME EXPIRED — EXTRACTION WINDOW CLOSED"
                    return self._snapshot_unlocked(t), True

                risk = min(1.0, max(0.0, float(collision_risk)))
                if (
                    risk >= self.cfg.collision_risk_threshold
                    and (t - self._last_damage_at) >= self.cfg.damage_cooldown_s
                ):
                    self._last_damage_at = t
                    self.hp = max(0, self.hp - self.cfg.damage_per_hit)
                    changed = True
                    if self.hp <= 0:
                        self.status = "lost"
                        self.active_event = "CRITICAL HULL FAILURE — TITAN OFFLINE"
                    else:
                        self.active_event = (
                            f"HULL IMPACT (dist {nearest_obstacle_dist:.2f}) — "
                            f"SHIELD -{self.cfg.damage_per_hit} ({self.hp}/{self.cfg.hp_max})"
                        )

            return self._snapshot_unlocked(t), changed

    def on_ability(self, ability: str, now: float | None = None) -> AbilityOutcome:
        """Handle player active ability (`radar_pulse` or post-win `free_roam`)."""
        with self._lock:
            t = self._clock() if now is None else now
            ab = (ability or "").strip().lower()

            if ab == "free_roam":
                if self.status == "won":
                    self.free_roam = True
                    self.status = "playing"
                    self.active_event = "FREE ROAM ENGAGED — EXPLORE AT WILL"
                return AbilityOutcome(state=self._snapshot_unlocked(t))

            if ab != "radar_pulse":
                return AbilityOutcome(state=self._snapshot_unlocked(t))

            if self.status != "playing":
                return AbilityOutcome(state=self._snapshot_unlocked(t))

            rem_cd = self._scan_cooldown_unlocked(t)
            if rem_cd > 0.0:
                self.active_event = f"PULSE RECHARGING ({rem_cd:.1f}s)"
                return AbilityOutcome(state=self._snapshot_unlocked(t), on_cooldown=True)

            self._last_scan_at = t
            if self.free_roam or self.artifacts_found >= self.cfg.artifacts_total:
                self.active_event = f"RADAR PULSE SWEEP — SECTOR {self.max_explored_ratio * 100:.0f}% MAPPED"
                return AbilityOutcome(state=self._snapshot_unlocked(t))

            target_label = self._next_beacon_label_unlocked()
            threshold = self._next_explore_threshold_unlocked()
            spatial = len(self.cfg.treasure_offsets) >= self.cfg.artifacts_total
            nearest = self._nearest_treasure_unlocked() if spatial else None
            matched = False
            confidence = 0.0
            if spatial:
                matched = nearest is not None and nearest[1] <= self.cfg.treasure_capture_radius
                if nearest and self.cfg.beacon_labels:
                    target_label = self.cfg.beacon_labels[min(nearest[0], len(self.cfg.beacon_labels) - 1)]
            elif self._vlm_judge is not None:
                matched, confidence = self._vlm_judge(target_label)
            else:
                explore_prog = self.max_explored_ratio / max(threshold, 0.05)
                travel_prog = self._travel_since_beacon / max(self.cfg.min_travel_per_beacon, 0.1)
                combined = max(explore_prog, 0.55 * explore_prog + 0.65 * travel_prog)
                matched = combined >= 0.85
                confidence = min(0.97, 0.78 + 0.14 * min(combined, 1.3)) if matched else min(0.64, 0.25 + 0.45 * combined)
            self.vlm_label = "" if spatial else target_label
            self.vlm_confidence = confidence

            triggered_prompt: str | None = None
            if matched:
                if spatial and nearest is not None:
                    self._captured_targets.add(nearest[0])
                self.artifacts_found += 1
                self._beacon_score += 400
                self._travel_since_beacon = 0.0
                if self._last_pose_xyz is not None:
                    self._last_beacon_xyz = self._last_pose_xyz

                if self.artifacts_found >= self.cfg.artifacts_total:
                    self.status = "won"
                    time_bonus = int(round(self._time_remaining_unlocked(t) * 2.0))
                    hp_bonus = int(self.hp * 3)
                    self._clear_bonus_score = time_bonus + hp_bonus
                    self.active_event = (
                        f"ALL {self.cfg.artifacts_total} BEACONS CAPTURED — MISSION COMPLETE! "
                        f"(+{time_bonus + hp_bonus} BONUS)"
                    )
                else:
                    if self.stage_idx < len(self.cfg.stage_prompts):
                        triggered_prompt = self.cfg.stage_prompts[self.stage_idx]
                        self.stage_idx += 1
                    self.active_event = (
                        f"SIGNAL LOCKED: {target_label.upper()} "
                        f"({self.artifacts_found}/{self.cfg.artifacts_total}) +400"
                    )
                return AbilityOutcome(
                    state=self._snapshot_unlocked(t),
                    triggered_prompt=triggered_prompt,
                    captured=True,
                )

            need_pct = int(round(threshold * 100))
            self.active_event = (
                f"WEAK SIGNAL ({confidence * 100:.0f}%) — ADVANCE FURTHER TO LOCK {target_label.upper()} "
                f"(TARGET {need_pct}% MAPPED)"
            )
            return AbilityOutcome(state=self._snapshot_unlocked(t), captured=False)
