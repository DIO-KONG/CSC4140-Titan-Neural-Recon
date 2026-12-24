#!/usr/bin/env python3
"""Fetch Poly Haven 100% CC0 2K EXR HDRIs, scanned 3D `.blend` assets (with textures),
and 1K PBR ground/wall textures into gitignored `.cache/assets/polyhaven/` for our
5 Blender Cycles photorealistic 16:9 level first frames.

Usage:
    ./.venv/bin/python scripts/assets/fetch_polyhaven_scenes.py
"""
from __future__ import annotations

import concurrent.futures
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PH_DIR = ROOT / ".cache" / "assets" / "polyhaven"
UA = "CSC4140-Research-SceneFetcher/1.0"

HDRIS = (
    "aarfontein_dusk",
    "abandoned_hopper_terminal_01",
    "aarfontein_dirt_road",
    "autumn_forest_04",
    "birbeck_street_underpass",
)

TEXTURES = (
    "aerial_rocks_04",
    "aerial_sand",
    "anti_slip_concrete",
    "concrete_block_wall",
    "gravel_concrete",
    "forest_ground_04",
    "mossy_cobblestone",
    "asphalt_02",
    "rustic_stone_wall",
)

MODELS = (
    "namaqualand_cliff_01",
    "namaqualand_boulder_02",
    "namaqualand_boulder_03",
    "namaqualand_boulder_04",
    "coastal_cliff_01",
    "boulder_01",
    "modular_fort_01",
    "modular_industrial_pipes_01",
    "modular_pipes",
    "Barrel_01",
    "Barrel_02",
    "concrete_road_barrier",
    "concrete_road_barrier_02",
    "old_military_crate",
    "ammo_box",
    "propane_tank",
    "hanging_industrial_lamp",
    "industrial_wall_lamp",
    "flood_lights",
    "portable_generator",
    "modular_chainlink_fence",
    "fir_tree_01",
    "fir_sapling_medium",
    "fern_02",
    "rock_moss_set_01",
    "rock_moss_set_02",
    "tree_stump_01",
    "dead_tree_trunk",
)


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=45) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)
    return dest


def fetch_hdri(asset_id: str) -> tuple[str, str]:
    info = fetch_json(f"https://api.polyhaven.com/files/{asset_id}")
    hdri = info.get("hdri", {})
    res = hdri.get("2k") or hdri.get("1k") or next(iter(hdri.values()))
    fmt = res.get("exr") or res.get("hdr") or next(iter(res.values()))
    url = fmt["url"]
    ext = Path(url).suffix or ".exr"
    dest = PH_DIR / "hdris" / f"{asset_id}{ext}"
    download_file(url, dest)
    return asset_id, str(dest.relative_to(ROOT))


def fetch_texture(asset_id: str) -> tuple[str, dict[str, str]]:
    info = fetch_json(f"https://api.polyhaven.com/files/{asset_id}")
    out = {}
    for ch in ("Diffuse", "nor_gl", "Rough", "Displacement"):
        ch_d = info.get(ch)
        if not isinstance(ch_d, dict):
            continue
        res = ch_d.get("1k") or ch_d.get("2k") or next(iter(ch_d.values()), None)
        if not isinstance(res, dict):
            continue
        fmt = res.get("jpg") or res.get("png") or next(iter(res.values()), None)
        if not isinstance(fmt, dict) or "url" not in fmt:
            continue
        url = fmt["url"]
        ext = Path(url).suffix or ".jpg"
        dest = PH_DIR / "textures" / asset_id / f"{asset_id}_{ch.lower()}{ext}"
        download_file(url, dest)
        out[ch.lower()] = str(dest.relative_to(ROOT))
    return asset_id, out


GLTF_PREFERRED_MODELS = {
    "ammo_box",
    "flood_lights",
    "old_military_crate",
    "portable_generator",
    "propane_tank",
}


def fetch_model(asset_id: str) -> tuple[str, str | None]:
    info = fetch_json(f"https://api.polyhaven.com/files/{asset_id}")
    fmt_order = ("gltf", "blend") if asset_id in GLTF_PREFERRED_MODELS else ("blend", "gltf")
    for fmt_key in fmt_order:
        sec = info.get(fmt_key, {})
        res = sec.get("1k") or sec.get("2k") or next(iter(sec.values()), None)
        if not isinstance(res, dict) or fmt_key not in res:
            continue
        entry = res[fmt_key]
        base_dir = PH_DIR / "models" / asset_id
        main_path = base_dir / f"{asset_id}.{fmt_key}"
        download_file(entry["url"], main_path)
        for rel, inc in (entry.get("include") or {}).items():
            if isinstance(inc, dict) and "url" in inc:
                download_file(inc["url"], base_dir / rel)
        return asset_id, str(main_path.relative_to(ROOT))
    return asset_id, None


def main() -> None:
    manifest: dict[str, dict] = {"hdris": {}, "textures": {}, "models": {}}

    print(f"[polyhaven] Fetching {len(HDRIS)} HDRIs, {len(TEXTURES)} PBR textures, {len(MODELS)} 3D models...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        f_hdris = [pool.submit(fetch_hdri, h) for h in HDRIS]
        f_tex = [pool.submit(fetch_texture, t) for t in TEXTURES]
        f_mod = [pool.submit(fetch_model, m) for m in MODELS]

        for fut in concurrent.futures.as_completed(f_hdris):
            k, v = fut.result()
            manifest["hdris"][k] = v
            print(f"  [hdri] {k} OK")
        for fut in concurrent.futures.as_completed(f_tex):
            k, v = fut.result()
            manifest["textures"][k] = v
            print(f"  [tex]  {k} ({list(v.keys())})")
        for fut in concurrent.futures.as_completed(f_mod):
            k, v = fut.result()
            if v:
                manifest["models"][k] = v
                print(f"  [mod]  {k} OK")
            else:
                print(f"  [mod]  {k} SKIPPED (no .blend)")

    out_json = PH_DIR / "scenes_manifest.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[polyhaven] Manifest saved to {out_json.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
