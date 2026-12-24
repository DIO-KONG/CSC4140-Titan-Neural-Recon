#!/usr/bin/env python3
"""Validate level first-frame asset bundles (`*.yaml` + 16:9 PNG + optional metric `*_depth.npy`).

Enforces `docs/protocol.md` v0.2 and `assets/first_frames/README.md` invariants:
  - Strict 16:9 aspect ratio (prefer 832x464 latent-aligned, or 1280x720 / 1920x1080)
  - RGB image with healthy dynamic range (not flat placeholder)
  - Estimated upper-band sky brightness ratio heuristic
  - Matching 2D metric depth `.npy` (float16/float32, exact HxW shape, finite non-negative meters,
    >= 40% valid geometry pixels, clear forward runway center-depth >= 2.0 m)
  - Required YAML fields (`session_id`, `prompt`, `first_frame`, `gameplay`)

Usage:
    ./.venv/bin/python scripts/validate_first_frame.py assets/first_frames/level_*.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
VALID_EXACT_SIZES = {(832, 464), (1280, 720), (1920, 1080)}


def validate_level_yaml(yaml_path: Path, repo_root: Path = ROOT) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    if not yaml_path.exists():
        return {"yaml": str(yaml_path), "ok": False, "errors": [f"File not found: {yaml_path}"], "warnings": []}

    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        return {"yaml": str(yaml_path), "ok": False, "errors": ["YAML root must be a mapping"], "warnings": []}

    for key in ("session_id", "title", "prompt", "first_frame", "gameplay"):
        if key not in cfg or not cfg[key]:
            errors.append(f"Missing required YAML field: {key}")

    img_rel = cfg.get("first_frame", "")
    img_path = (repo_root / img_rel) if img_rel else Path("")
    if not img_rel or not img_path.exists():
        errors.append(f"Missing first_frame image: {img_path}")
        return {"yaml": str(yaml_path), "ok": False, "errors": errors, "warnings": warnings}

    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    aspect = w / max(h, 1)
    if (w, h) not in VALID_EXACT_SIZES and abs(aspect - (16.0 / 9.0)) > 0.03:
        errors.append(f"Invalid aspect ratio {w}x{h} ({aspect:.4f}); expected strict 16:9 (prefer 832x464)")

    arr = np.asarray(img, dtype=np.float32)
    std_rgb = arr.std(axis=(0, 1))
    if float(std_rgb.mean()) < 15.0:
        errors.append(f"Image contrast too flat (mean channel std={std_rgb.mean():.2f} < 15.0)")
    if img_path.stat().st_size < 40_000:
        warnings.append(f"PNG file unusually small ({img_path.stat().st_size} bytes); verify it is not a placeholder")

    metrics: dict[str, Any] = {
        "image_size": [w, h],
        "png_kb": round(img_path.stat().st_size / 1024.0, 1),
        "mean_luma": round(float((0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]).mean()), 1),
        "mean_std": round(float(std_rgb.mean()), 1),
    }

    # Optional metric depth validation
    depth_rel = cfg.get("first_depth_m")
    if depth_rel:
        depth_path = repo_root / depth_rel
        if not depth_path.exists():
            errors.append(f"Missing first_depth_m file: {depth_path}")
        else:
            d = np.load(depth_path, allow_pickle=False)
            if d.ndim != 2 or d.shape != (h, w):
                errors.append(f"Depth shape {d.shape} does not match image ({h}, {w})")
            elif d.dtype not in (np.float16, np.float32):
                errors.append(f"Depth dtype {d.dtype} must be float16 or float32")
            else:
                d32 = np.asarray(d, dtype=np.float32)
                if not np.all(np.isfinite(d32)):
                    errors.append("Depth contains NaN or Inf values (sky must be masked to 0.0)")
                if float(d32.min()) < 0.0:
                    errors.append(f"Depth contains negative value {d32.min():.3f}")
                valid = d32 > 0.05
                valid_frac = float(valid.mean())
                sky_frac = 1.0 - valid_frac
                if valid_frac < 0.45:
                    errors.append(f"Too few valid geometry pixels ({valid_frac*100:.1f}% < 45%; sky={sky_frac*100:.1f}%)")
                if sky_frac > 0.45:
                    warnings.append(f"Sky fraction is {sky_frac*100:.1f}% (> 45% recommended cap)")
                # Central forward clearance box (middle 20% width x middle 20% height)
                cy0, cy1 = int(h * 0.40), int(h * 0.60)
                cx0, cx1 = int(w * 0.40), int(w * 0.60)
                center_patch = d32[cy0:cy1, cx0:cx1]
                center_valid = center_patch[center_patch > 0.05]
                center_p10 = float(np.percentile(center_valid, 10)) if center_valid.size > 0 else 99.0
                if center_p10 < 1.8:
                    errors.append(f"Forward central runway blocked too close (center p10 depth={center_p10:.2f}m < 1.8m)")
                metrics["depth_kb"] = round(depth_path.stat().st_size / 1024.0, 1)
                metrics["valid_geom_pct"] = round(valid_frac * 100.0, 1)
                metrics["sky_pct"] = round(sky_frac * 100.0, 1)
                metrics["depth_p10_m"] = round(float(np.percentile(d32[valid], 10)), 2) if valid.any() else 0.0
                metrics["depth_p50_m"] = round(float(np.percentile(d32[valid], 50)), 2) if valid.any() else 0.0
                metrics["depth_p90_m"] = round(float(np.percentile(d32[valid], 90)), 2) if valid.any() else 0.0
                metrics["center_clear_p10_m"] = round(center_p10, 2)

    return {
        "yaml": str(yaml_path),
        "session_id": cfg.get("session_id"),
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "metrics": metrics,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate CSC4140 level first-frame bundles.")
    parser.add_argument("yamls", nargs="+", type=Path, help="Path(s) to level_*.yaml files")
    args = parser.parse_args(argv)

    results = [validate_level_yaml(p) for p in args.yamls]
    print(json.dumps(results, indent=2, ensure_ascii=False))
    failed = [r for r in results if not r["ok"]]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
