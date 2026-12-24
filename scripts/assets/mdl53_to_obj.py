#!/usr/bin/env python3
"""Direct, lossless Titanfall 2 (MDL v53) LOD-0 mesh extractor -> Wavefront OBJ + metadata JSON.

Uses `.cache/assets/tf2/tools/mdl53.py` (from `taskinoz/r2-model-compiler`) to parse embedded
VTX + VVD blocks directly without intermediate DMX/SMD conversion errors.

Usage:
    ./.venv/bin/python scripts/assets/mdl53_to_obj.py <input.mdl> <output.obj>
"""
from __future__ import annotations

import json
import struct
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".cache" / "assets" / "tf2" / "tools"))
import mdl53  # noqa: E402


def extract_mdl53(mdl_path: Path, obj_path: Path) -> dict:
    d = mdl_path.read_bytes()
    m = mdl53.Model(d)
    h = m.hdr
    bones = m.bones()

    # Materials table
    textures: list[str] = []
    for i in range(h["numtextures"]):
        o = h["textureindex"] + i * 0x2C
        textures.append(mdl53.cstr(d, o + struct.unpack_from("<i", d, o)[0]))
    skins: list[list[int]] = []
    for fi in range(h["numskinfamilies"]):
        skins.append(
            list(
                struct.unpack_from(
                    "<%dh" % h["numskinref"],
                    d,
                    h["skinindex"] + fi * h["numskinref"] * 2,
                )
            )
        )

    # Attachments (camera, screens, panels)
    attachments: list[dict] = []
    att_sz = mdl53.size(mdl53.ATTACH_FIELDS)
    for i in range(h["numlocalattachments"]):
        ao = h["localattachmentindex"] + i * att_sz
        a = mdl53.u(mdl53.ATTACH_FIELDS, d, ao)
        name = mdl53.cstr(d, ao + a["sznameindex"])
        mat = a["local"]
        attachments.append(
            {
                "name": name,
                "bone_idx": a["localbone"],
                "bone_name": bones[a["localbone"]]["name"] if 0 <= a["localbone"] < len(bones) else "",
                "pos": [mat[3], mat[7], mat[11]],
                "mat3x4": list(mat),
            }
        )

    vvd = mdl53.u(mdl53.VVD_HDR, d, h["vvdOffset"]) if h["vvdSize"] else None
    vtx = mdl53.parse_vtx(d, h["vtxOffset"]) if h["vtxSize"] else None
    if not vvd or not vtx:
        raise RuntimeError(f"MDL {mdl_path} has no embedded VVD/VTX geometry")

    def vvd_vertex(vi: int):
        o = h["vvdOffset"] + vvd["vertexDataStart"] + vi * 48
        pos = struct.unpack_from("<3f", d, o + 16)
        nrm = struct.unpack_from("<3f", d, o + 28)
        uv = struct.unpack_from("<2f", d, o + 40)
        return pos, nrm, uv

    positions: list[tuple[float, float, float]] = []
    normals: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    vert_map: dict[int, int] = {}
    faces_by_mat: dict[str, list[tuple[int, int, int]]] = {}

    bp_sz = mdl53.size(mdl53.BODYPART_FIELDS)
    mod_sz = mdl53.size(mdl53.MODEL_FIELDS)

    for bpi in range(h["numbodyparts"]):
        bo = h["bodypartindex"] + bpi * bp_sz
        bp = mdl53.u(mdl53.BODYPART_FIELDS, d, bo)
        for mi in range(bp["nummodels"]):
            mo = bo + bp["modelindex"] + mi * mod_sz
            md = mdl53.u(mdl53.MODEL_FIELDS, d, mo)
            if md["nummeshes"] == 0:
                continue
            vstart = md["vertexindex"] // 48
            meshes = [
                mdl53.u(mdl53.MESH_FIELDS, d, mo + md["meshindex"] + k * 0x74)
                for k in range(md["nummeshes"])
            ]
            vmodel = vtx["bodyparts"][bpi]["models"][mi]
            ld = vmodel["lods"][0]  # Highest detail LOD 0
            for ei, me in enumerate(ld["meshes"]):
                mesh = meshes[ei]
                mat_idx = skins[0][mesh["material"]] if skins else mesh["material"]
                mat_name = textures[mat_idx].replace("\\", "/")
                clean_mat = mat_name.split("/")[-1] or f"mat_{mat_idx}"
                for sg in me["stripgroups"]:
                    go = sg["_off"]
                    verts = [
                        mdl53.u(mdl53.VTX_VERT, d, go + sg["vertOffset"] + k * 9)
                        for k in range(sg["numVerts"])
                    ]
                    idx = struct.unpack_from("<%dH" % sg["numIndices"], d, go + sg["indexOffset"])
                    for t in range(0, len(idx), 3):
                        tri_indices = []
                        # Reverse winding (0, 2, 1) matching decompile53.py
                        for c in (0, 2, 1):
                            vv = verts[idx[t + c]]
                            gvi = vstart + mesh["vertexoffset"] + vv["origMeshVertID"]
                            if gvi not in vert_map:
                                pos, nrm, uv = vvd_vertex(gvi)
                                # Flip V for standard OpenGL/Blender UV convention (Source V is top-down)
                                positions.append(pos)
                                normals.append(nrm)
                                uvs.append((uv[0], 1.0 - uv[1]))
                                vert_map[gvi] = len(positions)  # 1-based OBJ index
                            tri_indices.append(vert_map[gvi])
                        faces_by_mat.setdefault(clean_mat, []).append(tuple(tri_indices))

    obj_path.parent.mkdir(parents=True, exist_ok=True)
    with open(obj_path, "w", encoding="utf-8") as f:
        f.write(f"# Extracted from Titanfall 2 MDL v53: {mdl_path.name}\n")
        for x, y, z in positions:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in uvs:
            f.write(f"vt {u:.6f} {v:.6f}\n")
        for nx, ny, nz in normals:
            f.write(f"vn {nx:.6f} {ny:.6f} {nz:.6f}\n")
        for mat_name, tris in faces_by_mat.items():
            f.write(f"o {mat_name}\n")
            f.write(f"usemtl {mat_name}\n")
            for a, b, c in tris:
                f.write(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")

    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]
    zs = [p[2] for p in positions]
    meta = {
        "source_mdl": mdl_path.name,
        "num_verts": len(positions),
        "num_tris": sum(len(v) for v in faces_by_mat.values()),
        "materials": {k: len(v) for k, v in faces_by_mat.items()},
        "bbox": {
            "x": [min(xs), max(xs)],
            "y": [min(ys), max(ys)],
            "z": [min(zs), max(zs)],
        }
        if positions
        else {},
        "bones": [{"name": b["name"], "parent": b["parent"], "pos": list(b["pos"])} for b in bones],
        "attachments": attachments,
    }
    meta_path = obj_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: mdl53_to_obj.py <input.mdl> <output.obj>")
    info = extract_mdl53(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps({k: info[k] for k in ("source_mdl", "num_verts", "num_tris", "materials", "bbox")}, indent=2))
