"""Config-driven, pluggable closed-loop gameplay state machine (`server/game_loop.py`).

Implements `docs/protocol.md` v0.2 `game_state` contract without coupling to any single
hardcoded game theme or blocking the GPU inference thread:
  - Loads level gameplay rules, thresholds, beacon labels, and dynamic stage prompts from
    any `assets/first_frames/level_*.yaml` (or clean defaults).
  - Consumes real `LingBot-Map 2.0` `map_update` telemetry (`explored_ratio`, `collision_risk`,
    `pose_map_c2w`) for soft-collision shield damage with invulnerability cooldown and spatial
    exploration scoring.
  - Handles active `ability = "radar_pulse"` scans with cooldown, progressive forward-arc 3D beacon
    spawning with point-cloud obstacle clearance (calibrated to `pose_map_c2w` output scale),
    optional pluggable VLM referee callback, exploration-novelty fallback, automatic `stage_prompts`
    & `victory_prompt` world evolution, win/loss settlement, post-win `free_roam`, and `< 1 ms` reset.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence

import yaml


def _extract_horizontal_basis(
    pose_map_c2w: Sequence[Sequence[float]],
) -> tuple[tuple[float, float, float], tuple[float, float], tuple[float, float]] | None:
    """Extract `(origin_xyz, forward_xz, right_xz)` from a 4x4 OpenCV `pose_map_c2w` matrix.

    OpenCV camera frame: `+X` right, `+Y` down, `+Z` forward (optical axis = column 2 of R).
    In the horizontal `(X, Z)` plane:
      f_xz = normalize(R[0, 2], R[2, 2])
      r_xz = (f_z, -f_x)   # right-handed 90 deg clockwise around +Y (down): +Z -> +X, +X -> -Z
    """
    try:
        tx = float(pose_map_c2w[0][3])
        ty = float(pose_map_c2w[1][3])
        tz = float(pose_map_c2w[2][3])
        fx = float(pose_map_c2w[0][2])
        fz = float(pose_map_c2w[2][2])
    except (IndexError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (tx, ty, tz, fx, fz)):
        return None
    fn = math.hypot(fx, fz)
    if fn > 1e-5:
        f_xz = (fx / fn, fz / fn)
    else:
        f_xz = (0.0, 1.0)
    r_xz = (f_xz[1], -f_xz[0])
    return (tx, ty, tz), f_xz, r_xz


def _extract_torso_polar(
    origin: tuple[float, float, float],
    f_xz: tuple[float, float],
    r_xz: tuple[float, float],
    pts_src: Sequence[Sequence[float]],
    torso_half_y: float,
    min_r: float,
) -> list[tuple[float, float, float, float, float, float]]:
    """Transform torso-band 3D obstacle points into camera-local polar coordinates.

    Returns list of `(px, pz, r, ang_rad, v_f, v_r)` where:
      - `v_f` is signed distance along horizontal forward `f_xz`
      - `v_r` is signed distance along horizontal right `r_xz`
      - `ang_rad = atan2(v_r, v_f)` in `[-pi, pi]` (+right, -left)
    Excludes floor/ceiling (`|py - oy| > torso_half_y`) and near-field noise (`r < min_r`).
    """
    ox, oy, oz = origin
    fx, fz = f_xz
    rx, rz = r_xz
    out: list[tuple[float, float, float, float, float, float]] = []
    for p in pts_src:
        try:
            px, py, pz = float(p[0]), float(p[1]), float(p[2])
        except (IndexError, TypeError, ValueError):
            continue
        if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)):
            continue
        if abs(py - oy) > torso_half_y:
            continue
        dx, dz = px - ox, pz - oz
        v_f = dx * fx + dz * fz
        v_r = dx * rx + dz * rz
        r = math.hypot(v_f, v_r)
        if r < min_r:
            continue
        out.append((px, pz, r, math.atan2(v_r, v_f), v_f, v_r))
    return out


def _sector_free_space_depth(
    polar_pts: list[tuple[float, float, float, float, float, float]],
    ang_rad: float,
    cone_half_rad: float,
    corridor_half_w: float,
) -> tuple[float, int]:
    """Compute polar free-space visibility horizon `R_free(theta)` in front of reconstructed walls.

    Because monocular/streaming depth (`LingBot-Map 2.0`) only reconstructs the *visible front
    surface* of walls (leaving empty space behind them), spawning a beacon past `R_free(theta)`
    would place it inside or behind a wall. Taking the robust 10th-percentile depth of torso-band
    points inside the ray's angular cone (`|ang - theta| <= cone_half_rad`) or lateral safety
    corridor (`|perp| <= corridor_half_w`) guarantees candidates with `d <= 0.68 * R_free(theta)`
    lie strictly in open space in front of all observed walls.
    """
    if not polar_pts:
        return 1e6, 0
    ca, sa = math.cos(ang_rad), math.sin(ang_rad)
    dists: list[float] = []
    for _, _, r, pt_ang, v_f, v_r in polar_pts:
        # Angular difference wrapped to [-pi, pi]
        diff = pt_ang - ang_rad
        if diff > math.pi:
            diff -= 2.0 * math.pi
        elif diff < -math.pi:
            diff += 2.0 * math.pi
        if abs(diff) <= cone_half_rad:
            dists.append(r)
            continue
        proj = v_f * ca + v_r * sa
        if proj > 0.0:
            perp = abs(v_r * ca - v_f * sa)
            if perp <= corridor_half_w:
                dists.append(proj)
    if not dists:
        return 1e6, 0
    dists.sort()
    idx = int(0.10 * (len(dists) - 1))
    return dists[idx], len(dists)


def _candidate_obstacle_clearance(
    origin: tuple[float, float, float],
    cand: tuple[float, float, float],
    torso_pts_xz: list[tuple[float, float]],
) -> tuple[float, float]:
    """Return `(point_clearance, corridor_clearance)` in XZ relative to torso-band obstacle points."""
    if not torso_pts_xz:
        return 1e6, 1e6
    ox, _, oz = origin
    cx, _, cz = cand
    seg_x, seg_z = cx - ox, cz - oz
    seg_len = math.hypot(seg_x, seg_z)
    inv_len = 1.0 / max(seg_len, 1e-6)
    ux, uz = seg_x * inv_len, seg_z * inv_len

    min_pt = 1e6
    min_ray = 1e6
    for px, pz in torso_pts_xz:
        dp = math.hypot(px - cx, pz - cz)
        if dp < min_pt:
            min_pt = dp
        # Distance to open corridor segment from origin toward candidate
        rx, rz = px - ox, pz - oz
        proj = rx * ux + rz * uz
        if 0.15 * seg_len <= proj <= 0.95 * seg_len:
            perp = abs(rx * uz - rz * ux)
            if perp < min_ray:
                min_ray = perp
    return min_pt, min_ray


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
    # Calibrated to d_ref-normalized pose_map_c2w (real G4 walking moves ~0.025..0.05 units/s)
    min_travel_per_beacon: float = 0.20
    # Minimum additional explored_ratio required after a prior beacon if player hasn't walked min_travel_per_beacon
    min_explore_gain_per_beacon: float = 0.08
    # Anchor-based hysteresis deadband ignoring sub-1.5% d_ref stationary odometry jitter
    pose_step_deadband: float = 0.015
    # Progressive forward-arc 3D beacon geometry (base values at spatial_scale=1.0, i.e., real G4 d_ref space)
    enable_spatial_beacons: bool = True
    beacon_spawn_min_dist: float = 0.22
    beacon_spawn_max_dist: float = 0.36
    beacon_capture_radius: float = 0.14
    beacon_hint_radius: float = 0.50
    beacon_obstacle_clearance: float = 0.10
    beacon_offsets: tuple[tuple[float, float, float], ...] = ()
    stage_prompts: tuple[str, ...] = (
        "Golden dust storm rises across the valley as ancient monolith runes glow intensely.",
        "Twilight deepens and radiant cyan energy beams arc across the horizon.",
    )
    victory_prompt: str = (
        "Radiant golden-cyan orbital extraction light breaks through clearing Frontier skies as the sector stabilizes."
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
        victory_prompt = str(raw.get("victory_prompt") or gp.get("victory_prompt") or cls.victory_prompt)
        beacon_labels = gp.get("beacon_labels") or list(cls.beacon_labels)
        raw_offsets = gp.get("beacon_offsets")
        offsets: tuple[tuple[float, float, float], ...] = ()
        if isinstance(raw_offsets, list):
            try:
                parsed = tuple(tuple(float(v) for v in p) for p in raw_offsets)
                if all(len(p) == 3 and all(math.isfinite(v) for v in p) for p in parsed):
                    offsets = parsed
            except (TypeError, ValueError):
                offsets = ()
        cap_r = max(0.04, float(gp.get("beacon_capture_radius", cls.beacon_capture_radius)))
        hint_r = max(cap_r * 1.5, float(gp.get("beacon_hint_radius", cls.beacon_hint_radius)))
        spawn_min = max(cap_r * 1.1, float(gp.get("beacon_spawn_min_dist", cls.beacon_spawn_min_dist)))
        spawn_max = max(spawn_min, float(gp.get("beacon_spawn_max_dist", cls.beacon_spawn_max_dist)))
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
            min_travel_per_beacon=max(0.05, float(gp.get("min_travel_per_beacon", 0.20))),
            min_explore_gain_per_beacon=max(0.01, float(gp.get("min_explore_gain_per_beacon", 0.08))),
            pose_step_deadband=max(0.0, float(gp.get("pose_step_deadband", 0.015))),
            enable_spatial_beacons=bool(gp.get("enable_spatial_beacons", True)),
            beacon_spawn_min_dist=spawn_min,
            beacon_spawn_max_dist=spawn_max,
            beacon_capture_radius=cap_r,
            beacon_hint_radius=hint_r,
            beacon_obstacle_clearance=max(0.02, float(gp.get("beacon_obstacle_clearance", cls.beacon_obstacle_clearance))),
            beacon_offsets=offsets,
            stage_prompts=tuple(str(x) for x in stage_prompts),
            victory_prompt=victory_prompt,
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
        self._last_forward_xz: tuple[float, float] = (0.0, 1.0)
        self._last_right_xz: tuple[float, float] = (1.0, 0.0)
        self._odometry_anchor_xyz: tuple[float, float, float] | None = None
        self._last_beacon_xyz: tuple[float, float, float] | None = None
        self._active_beacon_xyz: tuple[float, float, float] | None = None
        self._captured_beacons_xyz: list[tuple[float, float, float]] = []
        self._latest_points_xyz: list[tuple[float, float, float]] = []
        self._beacon_occluded_streak: int = 0
        self._spatial_scale: float = 1.0
        self._explored_at_last_beacon: float = 0.0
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

    def _beacon_radii_unlocked(self) -> tuple[float, float]:
        s = self._spatial_scale
        cap_r = self.cfg.beacon_capture_radius * s
        hint_r = max(cap_r * 1.5, self.cfg.beacon_hint_radius * s)
        return cap_r, hint_r

    def _beacon_telemetry_unlocked(
        self,
    ) -> tuple[list[float] | None, str, float | None, float | None, float, bool]:
        """Compute `(xyz, label, dist, bearing_rad, proximity_0_1, in_range)` for the active beacon."""
        if (
            self.status != "playing"
            or self.free_roam
            or self.artifacts_found >= self.cfg.artifacts_total
            or self._active_beacon_xyz is None
            or self._last_pose_xyz is None
        ):
            return None, "", None, None, 0.0, False

        bx, by, bz = self._active_beacon_xyz
        tx, ty, tz = self._last_pose_xyz
        dist = math.dist((tx, ty, tz), (bx, by, bz))
        dx, dz = bx - tx, bz - tz
        fx, fz = self._last_forward_xz
        rx, rz = self._last_right_xz
        v_f = dx * fx + dz * fz
        v_r = dx * rx + dz * rz
        bearing = math.atan2(v_r, v_f) if (abs(v_r) + abs(v_f)) > 1e-6 else 0.0

        cap_r, hint_r = self._beacon_radii_unlocked()
        in_range = dist <= cap_r
        if in_range:
            prox = 1.0
        elif dist >= hint_r:
            prox = 0.0
        else:
            prox = (hint_r - dist) / max(1e-4, hint_r - cap_r)
            prox = min(1.0, max(0.0, prox))

        label = self._next_beacon_label_unlocked()
        return (
            [round(bx, 4), round(by, 4), round(bz, 4)],
            label,
            round(dist, 4),
            round(bearing, 4),
            round(prox, 4),
            in_range,
        )

    def _spawn_next_beacon_unlocked(
        self,
        origin: tuple[float, float, float],
        f_xz: tuple[float, float],
        r_xz: tuple[float, float],
        points_xyz: Sequence[Sequence[float]] | None = None,
    ) -> tuple[float, float, float]:
        """Spawn the next 3D beacon in a narrow, open forward corridor strictly in front of walls.

        Uses the polar free-space visibility horizon `R_free(theta)` over `theta in [-22, +22] deg`
        (expanding to `[-40, +40] deg` only if the entire narrow cone faces a close wall) and
        enforces `d_cand <= 0.68 * R_free(theta)` so beacons never spawn inside/behind reconstructed
        walls or force awkward 90-degree lateral turns.
        """
        s = self._spatial_scale
        cap_r, _ = self._beacon_radii_unlocked()
        clearance = self.cfg.beacon_obstacle_clearance * s
        ox, oy, oz = origin
        self._beacon_occluded_streak = 0

        # Optional explicit per-level YAML offsets override dynamic forward-arc generation
        if self.artifacts_found < len(self.cfg.beacon_offsets):
            off_r, off_y, off_f = self.cfg.beacon_offsets[self.artifacts_found]
            cand = (
                ox + s * (off_r * r_xz[0] + off_f * f_xz[0]),
                oy + s * off_y,
                oz + s * (off_r * r_xz[1] + off_f * f_xz[1]),
            )
            self._active_beacon_xyz = cand
            return cand

        # Progressive distance across beacons #1 -> #3 (stays within LingBot-Map local horizon)
        d_min = self.cfg.beacon_spawn_min_dist * s
        d_max = self.cfg.beacon_spawn_max_dist * s
        frac = self.artifacts_found / max(1, self.cfg.artifacts_total - 1)
        d_primary = d_min + (d_max - d_min) * (0.20 + 0.70 * frac)
        d_floor = max(cap_r * 1.25, 0.16 * s)

        # Gentle deterministic left/right heading preference inside comfortable central FOV
        digest = hashlib.sha256(f"{self.cfg.session_id}:{self.artifacts_found}".encode("utf-8")).digest()
        sign = 1.0 if (digest[0] % 2 == 0) else -1.0
        base_deg_table = (8.0 * sign, -12.0 * sign, 6.0 * sign)
        base_deg = base_deg_table[self.artifacts_found % len(base_deg_table)]

        # Transform torso-band obstacles into camera-local polar coordinates
        pts_src = points_xyz if points_xyz is not None else self._latest_points_xyz
        polar_pts = _extract_torso_polar(
            origin,
            f_xz,
            r_xz,
            pts_src,
            torso_half_y=0.30 * s,
            min_r=0.05 * s,
        )
        torso_xz = [(px, pz) for px, pz, _, _, _, _ in polar_pts]
        cone_half_rad = math.radians(9.0)
        corridor_half_w = max(0.06 * s, 0.75 * clearance)

        def _search_arc(angles_deg: Sequence[float]) -> tuple[tuple[float, float, float] | None, float]:
            best_valid: tuple[float, float, float] | None = None
            best_valid_score = -1e9
            for ang_deg in angles_deg:
                rad = math.radians(ang_deg)
                r_free, _ = _sector_free_space_depth(polar_pts, rad, cone_half_rad, corridor_half_w)
                # Hard wall-front guarantee: never place beyond 68% of nearest observed wall surface
                d_wall_cap = 0.68 * r_free
                dist = min(d_primary, d_wall_cap)
                if dist < d_floor:
                    continue

                ca, sa = math.cos(rad), math.sin(rad)
                dir_x = ca * f_xz[0] + sa * r_xz[0]
                dir_z = ca * f_xz[1] + sa * r_xz[1]
                cand = (ox + dist * dir_x, oy, oz + dist * dir_z)

                too_close_prev = any(
                    math.dist(cand, prev) < cap_r * 1.35 for prev in self._captured_beacons_xyz
                )
                if too_close_prev:
                    continue

                pt_clear, ray_clear = _candidate_obstacle_clearance(origin, cand, torso_xz)
                if pt_clear < clearance or ray_clear < 0.70 * clearance:
                    continue

                # Prefer widest open corridor, full comfortable distance, and gentle alignment to base_deg
                open_term = min(r_free, 1.8 * d_primary)
                clear_term = min(pt_clear, 2.5 * clearance)
                ang_penalty = 0.004 * s * abs(ang_deg - base_deg)
                score = 1.6 * open_term + 1.2 * clear_term + 0.9 * dist - ang_penalty
                if score > best_valid_score:
                    best_valid_score = score
                    best_valid = cand
            return best_valid, best_valid_score

        # 1) Narrow forward arc [-22, +22] deg (4-deg grid) — no awkward lateral 90-deg turns
        narrow_angles = tuple(float(a) for a in range(-22, 23, 4))
        chosen, _ = _search_arc(narrow_angles)

        # 2) Only if the entire narrow front cone is blocked by a close wall, search [-40, +40] deg
        if chosen is None:
            wider_angles = tuple(float(a) for a in range(-40, 41, 4) if abs(a) > 22)
            chosen, _ = _search_arc(wider_angles)

        # 3) Last-resort fallback: pick most open direction strictly in front of any observed wall
        if chosen is None:
            best_fb: tuple[float, float, float] | None = None
            best_fb_score = -1e9
            for ang_deg in range(-36, 37, 6):
                rad = math.radians(float(ang_deg))
                r_free, _ = _sector_free_space_depth(polar_pts, rad, cone_half_rad, corridor_half_w * 0.8)
                dist = max(cap_r * 1.05, min(d_primary, 0.68 * r_free))
                ca, sa = math.cos(rad), math.sin(rad)
                cand = (ox + dist * (ca * f_xz[0] + sa * r_xz[0]), oy, oz + dist * (ca * f_xz[1] + sa * r_xz[1]))
                pt_clear, _ = _candidate_obstacle_clearance(origin, cand, torso_xz)
                score = min(r_free, 1.5 * d_primary) + pt_clear - 0.005 * s * abs(ang_deg - base_deg)
                if score > best_fb_score:
                    best_fb_score = score
                    best_fb = cand
            chosen = best_fb if best_fb is not None else (ox + d_primary * f_xz[0], oy, oz + d_primary * f_xz[1])

        self._active_beacon_xyz = chosen
        return chosen

    def _snapshot_unlocked(self, now: float) -> dict[str, Any]:
        self.score = self._beacon_score + self._exploration_bonus_score + self._clear_bonus_score
        cap_r, hint_r = self._beacon_radii_unlocked()
        b_xyz, b_label, b_dist, b_bearing, b_prox, b_in_range = self._beacon_telemetry_unlocked()
        return {
            "type": "game_state",
            "status": self.status,
            "hp": int(self.hp),
            "hp_max": int(self.cfg.hp_max),
            "score": int(self.score),
            "artifacts_found": int(self.artifacts_found),
            "artifacts_total": int(self.cfg.artifacts_total),
            "explored_ratio": round(float(self.max_explored_ratio), 4),
            "time_remaining_s": round(self._time_remaining_unlocked(now), 2),
            "scan_cooldown_s": round(self._scan_cooldown_unlocked(now), 2),
            "active_event": self.active_event,
            "vlm_label": self.vlm_label,
            "vlm_confidence": round(float(self.vlm_confidence), 3),
            "stage_idx": int(self.stage_idx),
            "free_roam": bool(self.free_roam),
            "session_id": self.cfg.session_id,
            "active_beacon_xyz": b_xyz,
            "active_beacon_label": b_label,
            "beacon_distance": b_dist,
            "beacon_bearing_rad": b_bearing,
            "beacon_capture_radius": round(cap_r, 4),
            "beacon_hint_radius": round(hint_r, 4),
            "beacon_proximity": b_prox,
            "beacon_in_range": b_in_range,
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
        points_xyz: Sequence[Sequence[float]] | None = None,
        spatial_scale: float | None = None,
        now: float | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Ingest live 3D map telemetry for exploration scoring, beacon guidance & shield damage."""
        with self._lock:
            t = self._clock() if now is None else now
            changed = False

            if spatial_scale is not None and math.isfinite(spatial_scale) and spatial_scale > 0.05:
                self._spatial_scale = float(spatial_scale)

            if points_xyz is not None:
                cached: list[tuple[float, float, float]] = []
                # Retain up to 2048 points for dense polar free-space wall detection
                step_pts = max(1, len(points_xyz) // 2048)
                for p in points_xyz[::step_pts]:
                    try:
                        px, py, pz = float(p[0]), float(p[1]), float(p[2])
                        if math.isfinite(px) and math.isfinite(py) and math.isfinite(pz):
                            cached.append((px, py, pz))
                    except (IndexError, TypeError, ValueError):
                        continue
                self._latest_points_xyz = cached

            exp = min(1.0, max(0.0, float(explored_ratio)))
            self.explored_ratio = exp
            if exp > self.max_explored_ratio:
                self.max_explored_ratio = exp
                new_bonus = int(round(self.max_explored_ratio * 500.0))
                if new_bonus != self._exploration_bonus_score:
                    self._exploration_bonus_score = new_bonus
                    changed = True

            # Track camera pose & displacement in LingBot-Map world space
            if isinstance(pose_map_c2w, list) and len(pose_map_c2w) >= 3:
                basis = _extract_horizontal_basis(pose_map_c2w)
                if basis is not None:
                    cur, f_xz, r_xz = basis
                    self._last_forward_xz = f_xz
                    self._last_right_xz = r_xz
                    if self._odometry_anchor_xyz is None:
                        self._odometry_anchor_xyz = cur
                    else:
                        delta = math.dist(cur, self._odometry_anchor_xyz)
                        # Scale deadband & jump ceiling with active spatial_scale
                        deadband = self.cfg.pose_step_deadband * self._spatial_scale
                        max_jump = max(4.0, 4.0 * self._spatial_scale)
                        if delta >= max_jump:
                            self._odometry_anchor_xyz = cur
                        elif delta >= deadband:
                            self._travel_since_beacon += delta
                            self._total_travel += delta
                            self._odometry_anchor_xyz = cur
                    self._last_pose_xyz = cur

                    if (
                        self.status == "playing"
                        and not self.free_roam
                        and self.cfg.enable_spatial_beacons
                        and self.artifacts_found < self.cfg.artifacts_total
                    ):
                        if self._active_beacon_xyz is None:
                            self._spawn_next_beacon_unlocked(cur, f_xz, r_xz, self._latest_points_xyz)
                            changed = True
                        elif self.artifacts_found >= len(self.cfg.beacon_offsets):
                            # Anti-wall-drift & unreachable recovery guard for dynamic LingBot-Map beacons
                            cap_r, _ = self._beacon_radii_unlocked()
                            d_max_scaled = self.cfg.beacon_spawn_max_dist * self._spatial_scale
                            bx, by, bz = self._active_beacon_xyz
                            b_dist = math.dist(cur, (bx, by, bz))
                            dx, dz = bx - cur[0], bz - cur[2]
                            v_f = dx * f_xz[0] + dz * f_xz[1]
                            v_r = dx * r_xz[0] + dz * r_xz[1]
                            b_ang = math.atan2(v_r, v_f) if (abs(v_r) + abs(v_f)) > 1e-6 else 0.0

                            reanchor = b_dist > 2.4 * d_max_scaled
                            if not reanchor and b_dist > cap_r * 1.15 and len(self._latest_points_xyz) >= 12:
                                if abs(b_ang) <= math.radians(40.0):
                                    polar_pts = _extract_torso_polar(
                                        cur,
                                        f_xz,
                                        r_xz,
                                        self._latest_points_xyz,
                                        torso_half_y=0.30 * self._spatial_scale,
                                        min_r=0.05 * self._spatial_scale,
                                    )
                                    r_free, cnt = _sector_free_space_depth(
                                        polar_pts,
                                        b_ang,
                                        cone_half_rad=math.radians(8.0),
                                        corridor_half_w=0.06 * self._spatial_scale,
                                    )
                                    if cnt >= 3 and r_free < 0.78 * b_dist:
                                        self._beacon_occluded_streak += 1
                                    else:
                                        self._beacon_occluded_streak = 0
                                    if self._beacon_occluded_streak >= 2:
                                        reanchor = True
                                else:
                                    self._beacon_occluded_streak = 0
                            else:
                                self._beacon_occluded_streak = 0

                            if reanchor:
                                self._spawn_next_beacon_unlocked(cur, f_xz, r_xz, self._latest_points_xyz)
                                changed = True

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
                    self._active_beacon_xyz = None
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

            matched = False
            confidence = 0.0
            has_novelty = True
            using_spatial_beacon = (
                self._vlm_judge is None
                and self.cfg.enable_spatial_beacons
                and self._active_beacon_xyz is not None
                and self._last_pose_xyz is not None
            )
            _, _, b_dist, _, b_prox, b_in_range = self._beacon_telemetry_unlocked()

            if self._vlm_judge is not None:
                matched, confidence = self._vlm_judge(target_label)
            elif using_spatial_beacon:
                # Primary live spatial beacon capture: pilot must navigate into beacon_capture_radius
                # guided by the 3D cockpit holo-radar marker & top compass bearing diamond.
                matched = b_in_range
                if matched:
                    confidence = 0.96
                else:
                    confidence = min(0.74, 0.18 + 0.56 * b_prox)
            else:
                # Deterministic spatial-novelty + 3D exploration progress fallback (used when no
                # pose_map_c2w is supplied, or when enable_spatial_beacons=False).
                explore_prog = self.max_explored_ratio / max(threshold, 0.05)
                travel_prog = self._travel_since_beacon / max(
                    self.cfg.min_travel_per_beacon * self._spatial_scale, 0.05
                )
                new_explore = max(0.0, self.max_explored_ratio - self._explored_at_last_beacon)
                novelty_explore_prog = new_explore / max(self.cfg.min_explore_gain_per_beacon, 0.01)

                base_prog = max(
                    min(explore_prog, 1.3),
                    0.55 * min(explore_prog, 1.3) + 0.55 * min(travel_prog, 1.0),
                )
                if self.artifacts_found > 0:
                    novelty_prog = max(novelty_explore_prog, travel_prog)
                    has_novelty = novelty_prog >= 1.0
                else:
                    novelty_prog = max(explore_prog, travel_prog)
                    has_novelty = True

                if base_prog >= 0.85 and has_novelty:
                    matched = True
                    confidence = min(0.97, 0.78 + 0.14 * min(base_prog, 1.3))
                else:
                    eff_prog = min(base_prog, novelty_prog) if not has_novelty else base_prog
                    confidence = min(0.64, 0.25 + 0.45 * min(eff_prog, 1.0))

            self.vlm_label = target_label
            self.vlm_confidence = confidence

            triggered_prompt: str | None = None
            if matched:
                if self._active_beacon_xyz is not None:
                    self._captured_beacons_xyz.append(self._active_beacon_xyz)
                self._active_beacon_xyz = None
                self.artifacts_found += 1
                self._beacon_score += 400
                self._explored_at_last_beacon = self.max_explored_ratio
                self._travel_since_beacon = 0.0
                if self._last_pose_xyz is not None:
                    self._last_beacon_xyz = self._last_pose_xyz
                    self._odometry_anchor_xyz = self._last_pose_xyz

                if self.artifacts_found >= self.cfg.artifacts_total:
                    self.status = "won"
                    time_bonus = int(round(self._time_remaining_unlocked(t) * 2.0))
                    hp_bonus = int(self.hp * 3)
                    self._clear_bonus_score = time_bonus + hp_bonus
                    if self.cfg.victory_prompt:
                        triggered_prompt = self.cfg.victory_prompt
                    self.active_event = (
                        f"ALL {self.cfg.artifacts_total} BEACONS CAPTURED — MISSION COMPLETE! "
                        f"(+{time_bonus + hp_bonus} BONUS)"
                    )
                else:
                    if self.stage_idx < len(self.cfg.stage_prompts):
                        triggered_prompt = self.cfg.stage_prompts[self.stage_idx]
                        self.stage_idx += 1
                    # Immediately spawn next forward-arc beacon so radar & compass lock onto it
                    if self.cfg.enable_spatial_beacons and self._last_pose_xyz is not None:
                        self._spawn_next_beacon_unlocked(
                            self._last_pose_xyz,
                            self._last_forward_xz,
                            self._last_right_xz,
                            self._latest_points_xyz,
                        )
                    self.active_event = (
                        f"SIGNAL LOCKED: {target_label.upper()} "
                        f"({self.artifacts_found}/{self.cfg.artifacts_total}) +400"
                    )
                return AbilityOutcome(
                    state=self._snapshot_unlocked(t),
                    triggered_prompt=triggered_prompt,
                    captured=True,
                )

            if using_spatial_beacon:
                sig_pct = int(round(b_prox * 100))
                if b_prox > 0.05:
                    self.active_event = (
                        f"SIGNAL CLOSING ({sig_pct}%) — ADVANCE TO LOCK {target_label.upper()}"
                    )
                else:
                    dist_txt = f"{b_dist:.2f}" if b_dist is not None else "?"
                    self.active_event = (
                        f"RADAR PING (DIST {dist_txt}) — TRACK {target_label.upper()} ON COMPASS & RADAR"
                    )
            elif not has_novelty:
                self.active_event = (
                    f"SECTOR ALREADY SCANNED ({confidence * 100:.0f}%) — "
                    f"ADVANCE TO NEW TERRAIN TO LOCK {target_label.upper()}"
                )
            else:
                need_pct = int(round(threshold * 100))
                self.active_event = (
                    f"WEAK SIGNAL ({confidence * 100:.0f}%) — ADVANCE FURTHER TO LOCK {target_label.upper()} "
                    f"(TARGET {need_pct}% MAPPED)"
                )
            return AbilityOutcome(state=self._snapshot_unlocked(t), captured=False)
