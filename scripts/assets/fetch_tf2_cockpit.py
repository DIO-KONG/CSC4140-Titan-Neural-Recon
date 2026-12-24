#!/usr/bin/env python3
"""Fetch authentic Titanfall 2 first-person Titan cockpit MDLs (v53), pure-Python
MDL v53 decompiler (`r2-model-compiler`), native TF2 holo-screen VTFs, and
Poly Haven CC0 scanned metal PBR textures strictly into gitignored `.cache/`.

Usage:
    ./.venv/bin/python scripts/assets/fetch_tf2_cockpit.py
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache" / "assets"
TF2_DIR = CACHE / "tf2"
TOOLS_DIR = TF2_DIR / "tools"
MDL_DIR = TF2_DIR / "mdl"
DECOMP_DIR = TF2_DIR / "decompiled"
VTF_DIR = TF2_DIR / "vtf"
PH_TEX_DIR = CACHE / "polyhaven" / "textures"

UA = "CSC4140-Research-AssetFetcher/1.0"

R2_TOOLS_BASE = "https://raw.githubusercontent.com/taskinoz/r2-model-compiler/main/tools"
TF2_RAW_BASE = "https://raw.githubusercontent.com/Syampuuh/Titanfall2/master"

R2_TOOL_FILES = ("decompile53.py", "mdl53.py", "phy.py")

TF2_COCKPITS = {
    "medium": "models/weapons/arms/pov_titan_medium_cockpit.mdl",
    "heavy": "models/weapons/arms/pov_titan_heavy_cockpit.mdl",
    "light": "models/weapons/arms/pov_titan_light_cockpit.mdl",
}

TF2_HOLO_VTFS = {
    "holo_map_grid": "materials/models/holo_screens/holo_map_grid.vtf",
    "military_screen_grid": "materials/models/holo_screens/military_screen_grid_col.vtf",
    "generic_monitor_02": "materials/models/holo_screens/generic_static_monitor_screen_02_col.vtf",
}

POLYHAVEN_METAL_TEXTURES = (
    "metal_plate",
    "metal_plate_02",
    "blue_metal_plate",
    "green_metal_rust",
    "metal_grate_rusty",
    "rusty_metal",
)


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"[fetch] {url} -> {dest.relative_to(ROOT)}")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=30) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)
    return dest


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _decode_dxt1_block(block: bytes) -> list[tuple[int, int, int, int]]:
    c0, c1, bits = struct.unpack("<HHI", block)

    def rgb565(c: int) -> tuple[int, int, int]:
        r = ((c >> 11) & 0x1F) * 255 // 31
        g = ((c >> 5) & 0x3F) * 255 // 63
        b = (c & 0x1F) * 255 // 31
        return r, g, b

    r0, g0, b0 = rgb565(c0)
    r1, g1, b1 = rgb565(c1)
    if c0 > c1:
        pal = [
            (r0, g0, b0, 255),
            (r1, g1, b1, 255),
            ((2 * r0 + r1) // 3, (2 * g0 + g1) // 3, (2 * b0 + b1) // 3, 255),
            ((r0 + 2 * r1) // 3, (g0 + 2 * g1) // 3, (b0 + 2 * b1) // 3, 255),
        ]
    else:
        pal = [
            (r0, g0, b0, 255),
            (r1, g1, b1, 255),
            ((r0 + r1) // 2, (g0 + g1) // 2, (b0 + b1) // 2, 255),
            (0, 0, 0, 0),
        ]
    out = []
    for i in range(16):
        out.append(pal[(bits >> (2 * i)) & 0x3])
    return out


def _decode_dxt5_block(block: bytes) -> list[tuple[int, int, int, int]]:
    a0, a1 = block[0], block[1]
    abits = int.from_bytes(block[2:8], "little")
    if a0 > a1:
        apal = [a0, a1] + [((7 - i) * a0 + i * a1) // 7 for i in range(1, 7)]
    else:
        apal = [a0, a1] + [((5 - i) * a0 + i * a1) // 5 for i in range(1, 5)] + [0, 255]
    rgb = _decode_dxt1_block(block[8:16])
    out = []
    for i in range(16):
        a = apal[(abits >> (3 * i)) & 0x7]
        r, g, b, _ = rgb[i]
        out.append((r, g, b, a))
    return out


def decode_vtf_to_png(vtf_path: Path, png_path: Path) -> bool:
    """Best-effort Valve VTF v7.2-7.5 high-res mip decoder (DXT1/DXT5/BGRA8888/RGBA8888)."""
    data = vtf_path.read_bytes()
    if len(data) < 64 or data[:4] != b"VTF\x00":
        return False
    ver_maj, ver_min, header_size = struct.unpack_from("<III", data, 4)
    width, height = struct.unpack_from("<HH", data, 16)
    flags, frames, first_frame = struct.unpack_from("<IHH", data, 20)
    high_res_fmt = struct.unpack_from("<i", data, 52)[0]
    if width == 0 or height == 0 or width > 4096 or height > 4096:
        return False
    # Highest-res mip sits at the very end of the VTF file (VTF stores smallest->largest mips).
    # Format codes: 0=RGBA8888, 12=BGRA8888, 13=DXT1, 15=DXT5
    if high_res_fmt == 13:  # DXT1
        bw, bh = max(1, (width + 3) // 4), max(1, (height + 3) // 4)
        mip_bytes = bw * bh * 8
        raw = data[-mip_bytes:]
        img = Image.new("RGBA", (width, height))
        px = img.load()
        idx = 0
        for by in range(bh):
            for bx in range(bw):
                cols = _decode_dxt1_block(raw[idx : idx + 8])
                idx += 8
                for py in range(4):
                    for px_i in range(4):
                        x, y = bx * 4 + px_i, by * 4 + py
                        if x < width and y < height:
                            px[x, y] = cols[py * 4 + px_i]
        img.save(png_path)
        return True
    if high_res_fmt == 15:  # DXT5
        bw, bh = max(1, (width + 3) // 4), max(1, (height + 3) // 4)
        mip_bytes = bw * bh * 16
        raw = data[-mip_bytes:]
        img = Image.new("RGBA", (width, height))
        px = img.load()
        idx = 0
        for by in range(bh):
            for bx in range(bw):
                cols = _decode_dxt5_block(raw[idx : idx + 16])
                idx += 16
                for py in range(4):
                    for px_i in range(4):
                        x, y = bx * 4 + px_i, by * 4 + py
                        if x < width and y < height:
                            px[x, y] = cols[py * 4 + px_i]
        img.save(png_path)
        return True
    if high_res_fmt in (0, 12):  # RGBA8888 / BGRA8888
        mip_bytes = width * height * 4
        raw = data[-mip_bytes:]
        mode = "RGBA" if high_res_fmt == 0 else "RGBA"
        img = Image.frombytes(mode, (width, height), raw, "raw", "RGBA" if high_res_fmt == 0 else "BGRA")
        img.save(png_path)
        return True
    print(f"[vtf] Unsupported VTF format={high_res_fmt} ({ver_maj}.{ver_min}, {width}x{height}) for {vtf_path.name}")
    return False


def fetch_polyhaven_texture(asset_id: str, res: str = "1k") -> dict[str, Path]:
    """Download CC0 PBR maps (Diffuse, nor_gl, Rough, Metal) from Poly Haven API."""
    info = fetch_json(f"https://api.polyhaven.com/files/{asset_id}")
    out_dir = PH_TEX_DIR / asset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded: dict[str, Path] = {}
    for channel in ("Diffuse", "nor_gl", "Rough", "Metal", "AO", "arm"):
        ch_data = info.get(channel)
        if not isinstance(ch_data, dict):
            continue
        res_data = ch_data.get(res) or ch_data.get("2k") or next(iter(ch_data.values()), None)
        if not isinstance(res_data, dict):
            continue
        fmt_entry = res_data.get("jpg") or res_data.get("png") or next(iter(res_data.values()), None)
        if not isinstance(fmt_entry, dict) or "url" not in fmt_entry:
            continue
        url = fmt_entry["url"]
        ext = Path(url).suffix or ".jpg"
        dest = out_dir / f"{asset_id}_{channel.lower()}{ext}"
        download_file(url, dest)
        downloaded[channel.lower()] = dest
    return downloaded


def main() -> None:
    print("=== 1. Fetching pure-Python Titanfall 2 MDL v53 decompiler ===")
    for name in R2_TOOL_FILES:
        download_file(f"{R2_TOOLS_BASE}/{name}", TOOLS_DIR / name)

    print("=== 2. Fetching authentic Titanfall 2 cockpit MDLs (medium/heavy/light) ===")
    decompile_py = TOOLS_DIR / "decompile53.py"
    for variant, rel_path in TF2_COCKPITS.items():
        mdl_path = download_file(f"{TF2_RAW_BASE}/{rel_path}", MDL_DIR / Path(rel_path).name)
        raw_head = mdl_path.read_bytes()[:12]
        magic, ver, _ = struct.unpack("<4sii", raw_head)
        assert magic == b"IDST" and ver == 53, f"Unexpected MDL header for {mdl_path}: {magic} v{ver}"
        out_dir = DECOMP_DIR / variant
        out_dir.mkdir(parents=True, exist_ok=True)
        existing_smds = list(out_dir.glob("*.smd"))
        if not existing_smds:
            print(f"[decompile] Decompiling {mdl_path.name} -> {out_dir.relative_to(ROOT)}")
            res = subprocess.run(
                [sys.executable, str(decompile_py), str(mdl_path), str(out_dir)],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                print(res.stdout)
                print(res.stderr, file=sys.stderr)
                raise RuntimeError(f"decompile53.py failed for {variant} (rc={res.returncode})")
        smds = sorted(out_dir.glob("*.smd"))
        qcs = sorted(out_dir.glob("*.qc"))
        print(f"  [{variant}] QC={len(qcs)}, SMD={len(smds)} -> {[p.name for p in smds[:6]]}")

    print("=== 3. Fetching & decoding native TF2 holo-screen VTFs ===")
    for key, rel_path in TF2_HOLO_VTFS.items():
        vtf_path = download_file(f"{TF2_RAW_BASE}/{rel_path}", VTF_DIR / f"{key}.vtf")
        png_path = VTF_DIR / f"{key}.png"
        if not png_path.exists():
            ok = decode_vtf_to_png(vtf_path, png_path)
            print(f"  [vtf] {key}: decoded={ok}")

    print("=== 4. Fetching Poly Haven CC0 scanned metal PBR textures ===")
    manifest = {}
    for tex_id in POLYHAVEN_METAL_TEXTURES:
        files = fetch_polyhaven_texture(tex_id, res="1k")
        manifest[tex_id] = {k: str(v.relative_to(ROOT)) for k, v in files.items()}
        print(f"  [polyhaven] {tex_id}: {list(files.keys())}")
    (PH_TEX_DIR / "metal_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("=== DONE: All TF2 cockpit MDLs decompiled and PBR textures cached ===")


if __name__ == "__main__":
    main()
