"""Regression tests validating all 5 Blender-rendered level first frames, metric depth maps,
and authentic Titanfall 2 Draco GLB cockpit models."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from scripts.validate_first_frame import validate_level_yaml
from server.ws_server import _decode_first_depth_m

ROOT = Path(__file__).resolve().parents[1]


def test_all_five_rendered_first_frames_pass_validator() -> None:
    yamls = sorted((ROOT / "assets" / "first_frames").glob("level_0*.yaml"))
    assert len(yamls) == 5, f"Expected 5 level YAMLs, found {[p.name for p in yamls]}"
    for yml in yamls:
        res = validate_level_yaml(yml, repo_root=ROOT)
        assert res["ok"], f"{yml.name} failed validation: {res['errors']}"
        assert res["warnings"] == [], f"{yml.name} had warnings: {res['warnings']}"
        assert res["metrics"]["image_size"] == [832, 464]
        assert res["metrics"]["center_clear_p10_m"] >= 2.0


def test_metric_depth_files_decode_via_ws_server() -> None:
    for npy in sorted((ROOT / "assets" / "first_frames").glob("level_0*_depth.npy")):
        decoded = _decode_first_depth_m(npy.read_bytes(), expected_hw=(464, 832))
        assert decoded.shape == (464, 832)
        assert decoded.dtype == np.float32
        assert np.all(np.isfinite(decoded))
        assert float(decoded.min()) >= 0.0
        assert float((decoded > 0.05).mean()) >= 0.55


def test_two_tf2_cockpit_glbs_meet_size_and_node_contract() -> None:
    models_dir = ROOT / "client" / "public" / "models"
    expected = ["titan_cockpit_vanguard.glb", "titan_cockpit_imc_heavy.glb"]
    required_nodes = {
        "Cockpit_Root",
        "Console_Base",
        "Radar_Screen_Mount",
        "Joystick_Pivot",
        "Throttle_Pivot",
        "Status_LEDs",
    }
    for name in expected:
        p = models_dir / name
        assert p.is_file(), f"Missing GLB: {p}"
        data = p.read_bytes()
        assert len(data) <= 4 * 1024 * 1024, f"{name} exceeds 4 MiB ({len(data)} bytes)"
        magic, version, _ = struct.unpack("<4sII", data[:12])
        assert magic == b"glTF" and version == 2
        c0_len, _ = struct.unpack("<I4s", data[12:20])
        gltf = json.loads(data[20 : 20 + c0_len].decode("utf-8"))
        nodes = {n.get("name") for n in gltf.get("nodes", [])}
        missing = required_nodes - nodes
        assert not missing, f"{name} missing required nodes: {missing}"
        assert "KHR_draco_mesh_compression" in (gltf.get("extensionsUsed") or [])
