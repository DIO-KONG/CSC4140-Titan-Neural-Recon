"""Unit & WebSocket E2E tests for `server/game_loop.py`, `ws_server.py`, and `mock_server.py`."""
from __future__ import annotations

import asyncio
from pathlib import Path

import msgspec.msgpack
import pytest
import websockets

from scripts.mock_server import handle_client as mock_handle_client
from server.game_loop import GameLoopConfig, GameLoopManager
from server.recon_3d import ReconConfig, StreamingRecon3D
from server.world_engine import EngineConfig, WorldEngine
from server.ws_server import RealtimeStreamingServer

ROOT = Path(__file__).resolve().parents[1]


class FakeClock:
    def __init__(self, t0: float = 100.0) -> None:
        self.t = t0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += dt
        return self.t


def test_game_loop_config_loads_all_rendered_level_yamls() -> None:
    yamls = sorted((ROOT / "assets" / "first_frames").glob("level_0*.yaml"))
    assert len(yamls) >= 5
    for yml in yamls:
        cfg = GameLoopConfig.from_yaml(yml)
        assert cfg.session_id == yml.stem
        assert cfg.hp_max > 0
        assert cfg.artifacts_total == 3
        assert len(cfg.stage_prompts) >= 2
        assert len(cfg.beacon_labels) >= 3


def test_game_loop_collision_damage_cooldown_and_loss() -> None:
    clk = FakeClock(10.0)
    cfg = GameLoopConfig(hp_max=30, damage_per_hit=15, damage_cooldown_s=1.0, collision_risk_threshold=0.55)
    gl = GameLoopManager(cfg, clock=clk)

    # Below threshold -> no damage
    st, _ = gl.on_map_update(explored_ratio=0.1, collision_risk=0.40, nearest_obstacle_dist=1.5)
    assert st["hp"] == 30 and st["status"] == "playing"

    # First hit -> -15 HP
    st, changed = gl.on_map_update(explored_ratio=0.1, collision_risk=0.72, nearest_obstacle_dist=0.5)
    assert changed and st["hp"] == 15 and st["status"] == "playing"

    # Within cooldown -> no extra damage
    clk.advance(0.4)
    st, _ = gl.on_map_update(explored_ratio=0.1, collision_risk=0.85, nearest_obstacle_dist=0.4)
    assert st["hp"] == 15

    # After cooldown -> lethal hit -> lost
    clk.advance(0.7)
    st, changed = gl.on_map_update(explored_ratio=0.1, collision_risk=0.90, nearest_obstacle_dist=0.3)
    assert changed and st["hp"] == 0 and st["status"] == "lost"

    # Reset restores full HP and playing status
    st = gl.reset()
    assert st["hp"] == 30 and st["status"] == "playing" and st["score"] == 0


def test_game_loop_scan_capture_stage_prompt_win_and_free_roam() -> None:
    clk = FakeClock(50.0)
    cfg = GameLoopConfig(
        artifacts_total=2,
        scan_cooldown_s=2.0,
        exploration_thresholds=(0.15, 0.35),
        stage_prompts=("Stage shift prompt 1",),
        beacon_labels=("Beacon One", "Beacon Two"),
    )
    gl = GameLoopManager(cfg, clock=clk)

    # Weak signal before exploring
    out0 = gl.on_ability("radar_pulse")
    assert not out0.captured and out0.state["artifacts_found"] == 0

    # Immediate re-scan blocked by cooldown
    clk.advance(0.5)
    out_cd = gl.on_ability("radar_pulse")
    assert out_cd.on_cooldown and not out_cd.captured

    # Advance past cooldown + explore -> captures beacon 1 & triggers stage prompt
    clk.advance(2.1)
    gl.on_map_update(explored_ratio=0.20, collision_risk=0.1)
    out1 = gl.on_ability("radar_pulse")
    assert out1.captured
    assert out1.triggered_prompt == "Stage shift prompt 1"
    assert out1.state["artifacts_found"] == 1
    assert out1.state["score"] >= 400

    # Advance past cooldown + reach second threshold -> win!
    clk.advance(2.5)
    gl.on_map_update(explored_ratio=0.40, collision_risk=0.1)
    out2 = gl.on_ability("radar_pulse")
    assert out2.captured and out2.state["status"] == "won"
    assert out2.state["artifacts_found"] == 2

    # Post-win free roam transition
    out_fr = gl.on_ability("free_roam")
    assert out_fr.state["status"] == "playing" and out_fr.state["free_roam"] is True


def test_game_loop_timeout_loss() -> None:
    clk = FakeClock(0.0)
    gl = GameLoopManager(GameLoopConfig(time_limit_s=20.0), clock=clk)
    clk.advance(21.0)
    st, changed = gl.tick()
    assert changed and st["status"] == "lost" and st["time_remaining_s"] == 0.0


def test_mock_server_ws_closed_loop_game_state_and_reset() -> None:
    async def _run() -> None:
        async with websockets.serve(
            lambda ws: mock_handle_client(ws, default_fps=60, enable_intro_sweep=False),
            "127.0.0.1",
            0,
            max_size=2**23,
        ) as server:
            port = server.sockets[0].getsockname()[1]
            uri = f"ws://127.0.0.1:{port}/v1/realtime_video/generate"
            async with websockets.connect(uri, max_size=2**23) as ws:
                await ws.send(
                    msgspec.msgpack.encode(
                        {
                            "type": "init",
                            "session_id": "level_01_dusk_ruins",
                            "size": "832x464",
                            "fps": 60,
                            "enable_3d_map": True,
                        }
                    )
                )
                got_ready = False
                game_states: list[dict] = []
                for _ in range(12):
                    msg = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=3.0))
                    if msg["type"] == "ready":
                        got_ready = True
                    elif msg["type"] == "game_state":
                        game_states.append(msg)
                        if got_ready:
                            break
                assert got_ready
                assert game_states and game_states[0]["session_id"] == "level_01_dusk_ruins"
                assert game_states[0]["hp"] == 100

                # Trigger radar_pulse ability via composite_input
                await ws.send(
                    msgspec.msgpack.encode(
                        {
                            "type": "event",
                            "event_id": 1,
                            "kind": "composite_input",
                            "payload": {"input_types": ["ability"], "ability": "radar_pulse"},
                        }
                    )
                )
                pulse_state = None
                for _ in range(40):
                    msg = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=3.0))
                    if msg["type"] == "game_state" and msg.get("vlm_label"):
                        pulse_state = msg
                        break
                assert pulse_state is not None
                assert pulse_state["vlm_label"] == "Cyan Monolith Shard"

                # Trigger reset and verify fresh game_state
                await ws.send(msgspec.msgpack.encode({"type": "reset", "event_id": 2}))
                reset_state = None
                for _ in range(40):
                    msg = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=3.0))
                    if msg["type"] == "game_state" and msg.get("vlm_label") == "" and msg["score"] == 0:
                        reset_state = msg
                        break
                assert reset_state is not None

    asyncio.run(_run())


def test_ws_server_dry_game_state_and_metric_depth_anchor() -> None:
    async def _run() -> None:
        cfg = EngineConfig(backend="dry", dry_chunk_seconds=0.05, enable_intro_sweep=False)
        recon_cfg = ReconConfig(backend="dry", enable_metric_depth_anchor=True)
        engine = WorldEngine(cfg)
        engine.build_and_start()
        recon = StreamingRecon3D(recon_cfg)
        recon.start()
        srv = RealtimeStreamingServer(engine, recon=recon, enable_game_loop=True)
        srv.attach_loop(asyncio.get_running_loop())

        lvl_dir = ROOT / "assets" / "first_frames"
        first_frame_bytes = (lvl_dir / "level_02_industrial_corridor.png").read_bytes()
        first_depth_bytes = (lvl_dir / "level_02_industrial_corridor_depth.npy").read_bytes()

        try:
            async with websockets.serve(srv.handle_client, "127.0.0.1", 0, max_size=2**23) as server:
                port = server.sockets[0].getsockname()[1]
                async with websockets.connect(f"ws://127.0.0.1:{port}/v1/realtime_video/generate", max_size=2**23) as ws:
                    await ws.send(
                        msgspec.msgpack.encode(
                            {
                                "type": "init",
                                "session_id": "level_02_industrial_corridor",
                                "prompt": "corridor test",
                                "first_frame": first_frame_bytes,
                                "first_depth_m": first_depth_bytes,
                                "enable_3d_map": True,
                            }
                        )
                    )
                    seen_types: set[str] = set()
                    got_session = None
                    for _ in range(60):
                        msg = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=5.0))
                        seen_types.add(msg["type"])
                        if msg["type"] == "game_state":
                            got_session = msg.get("session_id")
                        if {"ready", "frame", "game_state"}.issubset(seen_types):
                            break
                    assert {"ready", "frame", "game_state"}.issubset(seen_types)
                    assert got_session == "level_02_industrial_corridor"
        finally:
            recon.close()
            engine.close()

    asyncio.run(_run())


def _pose_at(x: float, y: float, z: float) -> list[list[float]]:
    return [
        [1.0, 0.0, 0.0, x],
        [0.0, 1.0, 0.0, y],
        [0.0, 0.0, 1.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ]


def test_game_loop_blocks_standing_still_cheese_even_if_explored_saturated() -> None:
    """Regression test (exploration fallback): player cannot stand still and spam Space 3x to win in 9s."""
    clk = FakeClock(200.0)
    cfg = GameLoopConfig(
        artifacts_total=3,
        scan_cooldown_s=3.0,
        exploration_thresholds=(0.18, 0.36, 0.55),
        min_travel_per_beacon=0.20,
        min_explore_gain_per_beacon=0.08,
        pose_step_deadband=0.015,
        enable_spatial_beacons=False,
    )
    gl = GameLoopManager(cfg, clock=clk)

    # 1) Normal post-prefix baseline (0.06) + stationary odometry jitter (< 0.015) cannot capture Beacon #1
    for i in range(10):
        jitter = 0.008 if (i % 2 == 0) else 0.0
        gl.on_map_update(explored_ratio=0.06, collision_risk=0.0, pose_map_c2w=_pose_at(jitter, 0.0, jitter))
    out0 = gl.on_ability("radar_pulse")
    assert not out0.captured
    assert gl._travel_since_beacon == 0.0

    # 2) Even if explored_ratio suddenly saturates to 1.0 (e.g. legacy replay), standing still
    #    can at most lock Beacon #1; Beacon #2 MUST be rejected until player physically moves!
    clk.advance(3.5)
    gl.on_map_update(explored_ratio=1.0, collision_risk=0.0, pose_map_c2w=_pose_at(0.0, 0.0, 0.0))
    out1 = gl.on_ability("radar_pulse")
    assert out1.captured and out1.state["artifacts_found"] == 1

    # Stand still with minor jitter after cooldown -> MUST NOT lock Beacon #2
    clk.advance(3.5)
    for i in range(6):
        j = 0.009 if (i % 2 == 0) else 0.0
        gl.on_map_update(explored_ratio=1.0, collision_risk=0.0, pose_map_c2w=_pose_at(j, 0.0, 0.0))
    out2_blocked = gl.on_ability("radar_pulse")
    assert not out2_blocked.captured
    assert out2_blocked.state["artifacts_found"] == 1
    assert "ALREADY SCANNED" in out2_blocked.state["active_event"]

    # Walk genuinely (>= 0.20 units in small 0.01 increments -> anchor hysteresis accumulates smoothly!)
    clk.advance(3.5)
    for step in range(1, 25):
        gl.on_map_update(explored_ratio=1.0, collision_risk=0.0, pose_map_c2w=_pose_at(0.0, 0.0, 0.01 * step))
    out2_ok = gl.on_ability("radar_pulse")
    assert out2_ok.captured and out2_ok.state["artifacts_found"] == 2


def test_progressive_3d_beacon_spawner_avoidance_capture_and_victory_prompt() -> None:
    """Verify progressive forward-arc 3D beacon spawning, point-cloud obstacle clearance, and full win loop."""
    clk = FakeClock(300.0)
    cfg = GameLoopConfig(
        session_id="tf2_01_crashsite_outpost",
        artifacts_total=3,
        scan_cooldown_s=2.0,
        beacon_spawn_min_dist=0.22,
        beacon_spawn_max_dist=0.36,
        beacon_capture_radius=0.14,
        beacon_hint_radius=0.50,
        beacon_obstacle_clearance=0.10,
        stage_prompts=("Stage prompt 1", "Stage prompt 2"),
        victory_prompt="Victory orbital extraction beam!",
    )
    gl = GameLoopManager(cfg, clock=clk)

    # Dense obstacle wall on the right-front sector (x in [0.02..0.25], z in [0.15..0.35]) -> spawner must avoid it
    wall_pts = [[x, 0.0, z] for x in (0.04, 0.08, 0.12, 0.16, 0.20) for z in (0.18, 0.24, 0.30)]
    st0, changed = gl.on_map_update(
        explored_ratio=0.06,
        collision_risk=0.0,
        pose_map_c2w=_pose_at(0.0, 0.0, 0.0),
        points_xyz=wall_pts,
        spatial_scale=1.0,
    )
    assert changed
    b1 = st0["active_beacon_xyz"]
    assert b1 is not None and len(b1) == 3
    assert b1[2] > 0.10  # Forward arc (+Z)
    # Must steer clear of every wall point by >= clearance
    assert all(((b1[0] - wx) ** 2 + (b1[2] - wz) ** 2) ** 0.5 >= 0.095 for wx, _, wz in wall_pts)
    assert st0["beacon_in_range"] is False
    assert 0.0 < st0["beacon_proximity"] < 1.0

    # Standing at origin -> cannot capture Beacon #1
    miss = gl.on_ability("radar_pulse")
    assert not miss.captured and miss.state["artifacts_found"] == 0

    # Navigate sequentially to Beacon #1, #2, #3 -> triggers stage_prompts[0], [1], and victory_prompt!
    expected_prompts = ["Stage prompt 1", "Stage prompt 2", "Victory orbital extraction beam!"]
    cur_beacon = b1
    for idx, exp_prompt in enumerate(expected_prompts):
        clk.advance(2.5)
        st_near, _ = gl.on_map_update(
            explored_ratio=0.10 * (idx + 1),
            collision_risk=0.0,
            pose_map_c2w=_pose_at(cur_beacon[0], cur_beacon[1], cur_beacon[2] - 0.05),
            points_xyz=[],
            spatial_scale=1.0,
        )
        assert st_near["beacon_in_range"] is True
        assert st_near["beacon_proximity"] == 1.0
        # Beacon is dead ahead (+Z), so bearing must be ~0 rad
        assert abs(st_near["beacon_bearing_rad"]) < 0.05

        out = gl.on_ability("radar_pulse")
        assert out.captured is True
        assert out.triggered_prompt == exp_prompt
        assert out.state["artifacts_found"] == idx + 1
        if idx < 2:
            # Next beacon must spawn immediately ahead of the new pose
            nxt = out.state["active_beacon_xyz"]
            assert nxt is not None and nxt != cur_beacon
            assert out.state["beacon_in_range"] is False
            cur_beacon = nxt
        else:
            assert out.state["status"] == "won"
            assert out.state["active_beacon_xyz"] is None


def test_beacon_spatial_scale_adapts_mock_vs_g4_and_bearing_sign() -> None:
    """Verify spatial_scale=8.0 scales radii cleanly for Mock Server and bearing sign matches OpenCV (+right/-left)."""
    clk = FakeClock(10.0)
    gl = GameLoopManager(GameLoopConfig(), clock=clk)
    st, _ = gl.on_map_update(
        explored_ratio=0.08,
        collision_risk=0.0,
        pose_map_c2w=_pose_at(0.0, 0.0, 0.0),
        spatial_scale=8.0,
    )
    assert st["beacon_capture_radius"] == pytest.approx(0.14 * 8.0, abs=1e-3)
    assert st["beacon_hint_radius"] == pytest.approx(0.50 * 8.0, abs=1e-3)
    dist = st["beacon_distance"]
    assert dist is not None and 1.4 <= dist <= 3.2

    # Explicitly test OpenCV bearing sign: camera facing +Z, beacon at (+1, 0, +1) -> +pi/4 (right), (-1, 0, +1) -> -pi/4 (left)
    gl._active_beacon_xyz = (1.0, 0.0, 1.0)
    snap_r = gl.snapshot()
    assert snap_r["beacon_bearing_rad"] == pytest.approx(0.7854, abs=1e-2)

    gl._active_beacon_xyz = (-1.0, 0.0, 1.0)
    snap_l = gl.snapshot()
    assert snap_l["beacon_bearing_rad"] == pytest.approx(-0.7854, abs=1e-2)


def test_polar_horizon_prevents_behind_wall_spawn_narrow_arc_and_reanchors_on_wall_drift() -> None:
    """Verify beacons never spawn behind a front-surface wall, stay in narrow forward arc, and re-anchor if occluded."""
    clk = FakeClock(400.0)
    cfg = GameLoopConfig(
        session_id="tf2_02_kodai_reactor_bay",
        beacon_spawn_min_dist=0.22,
        beacon_spawn_max_dist=0.36,
        beacon_capture_radius=0.14,
        beacon_obstacle_clearance=0.08,
    )
    gl = GameLoopManager(cfg, clock=clk)

    # 1) Single-surface thin wall across the entire forward field at z = 0.29 (empty space behind at z > 0.29)
    #    Old Euclidean clearance could punch behind the wall; polar R_free(theta) MUST cap depth <= 0.68 * 0.29!
    thin_wall = [[x * 0.03, 0.0, 0.29] for x in range(-12, 13)]
    st_wall, _ = gl.on_map_update(
        explored_ratio=0.06,
        collision_risk=0.0,
        pose_map_c2w=_pose_at(0.0, 0.0, 0.0),
        points_xyz=thin_wall,
        spatial_scale=1.0,
    )
    b_wall = st_wall["active_beacon_xyz"]
    assert b_wall is not None
    assert b_wall[2] <= 0.22  # Strictly in front of the z=0.29 wall surface!
    assert abs(st_wall["beacon_bearing_rad"]) <= 0.45  # Narrow forward arc (<= ~26 deg, never 90 deg)

    # 2) Anti-wall-drift guard: spawn a beacon in open space at z ~ 0.25, then inject a new wall at z = 0.16
    #    in front of it across 2 map_update frames -> beacon must automatically re-anchor safely!
    gl2 = GameLoopManager(cfg, clock=clk)
    st_open, _ = gl2.on_map_update(
        explored_ratio=0.06,
        collision_risk=0.0,
        pose_map_c2w=_pose_at(0.0, 0.0, 0.0),
        points_xyz=[],
        spatial_scale=1.0,
    )
    orig_b = st_open["active_beacon_xyz"]
    assert orig_b is not None and orig_b[2] >= 0.20
    # Place a newly reconstructed wall strictly between player and orig_b on the right/center, leaving left open
    bx, _, bz = orig_b
    new_wall = [[bx + dx * 0.02, 0.0, bz * 0.55] for dx in range(-6, 7)]
    gl2.on_map_update(
        explored_ratio=0.07,
        collision_risk=0.0,
        pose_map_c2w=_pose_at(0.0, 0.0, 0.0),
        points_xyz=new_wall,
        spatial_scale=1.0,
    )
    st_reanchor, changed = gl2.on_map_update(
        explored_ratio=0.08,
        collision_risk=0.0,
        pose_map_c2w=_pose_at(0.0, 0.0, 0.0),
        points_xyz=new_wall,
        spatial_scale=1.0,
    )
    assert changed is True
    assert st_reanchor["active_beacon_xyz"] != orig_b



