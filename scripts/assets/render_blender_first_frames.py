#!/usr/bin/env python3
"""Render 5 photorealistic 16:9 (832x464, hFOV=90 deg, roll=0, pitch=0) level first frames
using portable Blender 4.2.23 LTS Cycles GPU (OptiX/CUDA) + Poly Haven CC0 HDRIs,
photogrammetry 3D models, and PBR materials, while exporting physically exact metric
Z-depth maps (`*_depth.npy`) and v0.2 level YAML configs (`assets/first_frames/level_01..05.yaml`).

Usage:
    ./.tools/blender/blender --background --python scripts/assets/render_blender_first_frames.py
    ./.tools/blender/blender --background --python scripts/assets/render_blender_first_frames.py -- --only level_01_dusk_ruins
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Vector

ROOT = Path(__file__).resolve().parents[2]
PH_DIR = ROOT / ".cache" / "assets" / "polyhaven"
MANIFEST_PATH = PH_DIR / "scenes_manifest.json"
OUT_DIR = ROOT / "assets" / "first_frames"
CLIENT_LVL_DIR = ROOT / "client" / "public" / "levels"
PREV_DIR = ROOT / ".cache" / "assets" / "previews" / "first_frames"

W, H = 832, 464
CAM_Z = 2.0


def setup_cycles(samples: int = 64) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            devs = [d for d in prefs.devices if d.type == backend]
            if devs:
                for d in prefs.devices:
                    d.use = d.type == backend
                break
        except Exception:
            continue
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.volume_bounces = 1
    scene.render.resolution_x = W
    scene.render.resolution_y = H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 15

    # AgX cinematic color management (Blender 4.2 native)
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0


def reset_scene(samples: int = 64) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_cycles(samples=samples)


def setup_camera() -> bpy.types.Object:
    cd = bpy.data.cameras.new("Pinhole90")
    cd.lens_unit = "FOV"
    cd.angle = math.radians(90.0)  # Exact horizontal FOV = 90 deg at 832x464 (vFOV ~= 58.7 deg)
    cd.clip_start = 0.08
    cd.clip_end = 450.0
    cam = bpy.data.objects.new("Pinhole90", cd)
    cam.location = Vector((0.0, 0.0, CAM_Z))
    # Level horizon: roll=0, pitch=0, looking along +Y, +Z up
    cam.rotation_euler = Euler((math.radians(90.0), 0.0, 0.0), "XYZ")
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    return cam


def setup_hdri_world(
    hdri_rel: str,
    strength: float = 1.0,
    rot_z_deg: float = 0.0,
    exposure_mult: float = 1.0,
    mist_strength: float = 0.0,
    mist_color: tuple[float, float, float] = (0.75, 0.58, 0.46),
    mist_start: float = 12.0,
    mist_depth: float = 75.0,
) -> None:
    world = bpy.data.worlds.new("SceneWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = strength * exposure_mult
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    hdri_path = ROOT / hdri_rel
    if hdri_path.exists():
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(rot_z_deg))
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(hdri_path), check_existing=True)
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])

    # Configure physically-clean Compositor Mist Pass (never pollutes Z-depth pass!)
    world.mist_settings.use_mist = True
    world.mist_settings.start = mist_start
    world.mist_settings.depth = mist_depth
    world.mist_settings.falloff = "QUADRATIC"
    bpy.context.scene["_mist_strength"] = float(mist_strength)
    bpy.context.scene["_mist_color"] = list(mist_color)


def make_pbr_mat(
    manifest: dict,
    name: str,
    tex_id: str,
    uv_scale: float = 8.0,
    rough_mult: float = 1.0,
    tint: tuple[float, float, float] | None = None,
    tint_fac: float = 0.25,
    normal_strength: float = 1.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (uv_scale, uv_scale, uv_scale)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    tinfo = dict(manifest["textures"].get(tex_id, {}))
    # Fallback to on-disk Poly Haven textures fetched in Step 2 (e.g. metal_plate_02, rusty_metal)
    tdir = PH_DIR / "textures" / tex_id
    if not tinfo and tdir.is_dir():
        for ch in ("diffuse", "nor_gl", "rough", "metal", "displacement"):
            for ext in (".jpg", ".png"):
                cand = tdir / f"{tex_id}_{ch}{ext}"
                if cand.exists():
                    tinfo[ch] = str(cand.relative_to(ROOT))
                    break
    if "metal" in tinfo:
        tm = nt.nodes.new("ShaderNodeTexImage")
        tm.image = bpy.data.images.load(str(ROOT / tinfo["metal"]), check_existing=True)
        tm.image.colorspace_settings.name = "Non-Color"
        nt.links.new(mp.outputs["Vector"], tm.inputs["Vector"])
        nt.links.new(tm.outputs["Color"], bsdf.inputs["Metallic"])
    if "diffuse" in tinfo:
        td = nt.nodes.new("ShaderNodeTexImage")
        td.image = bpy.data.images.load(str(ROOT / tinfo["diffuse"]), check_existing=True)
        nt.links.new(mp.outputs["Vector"], td.inputs["Vector"])
        if tint is not None:
            mx = nt.nodes.new("ShaderNodeMix")
            mx.data_type = "RGBA"
            mx.blend_type = "MULTIPLY"
            mx.inputs["Factor"].default_value = tint_fac
            mx.inputs["B"].default_value = (*tint, 1.0)
            nt.links.new(td.outputs["Color"], mx.inputs["A"])
            nt.links.new(mx.outputs["Result"], bsdf.inputs["Base Color"])
        else:
            nt.links.new(td.outputs["Color"], bsdf.inputs["Base Color"])
    if "rough" in tinfo:
        tr = nt.nodes.new("ShaderNodeTexImage")
        tr.image = bpy.data.images.load(str(ROOT / tinfo["rough"]), check_existing=True)
        tr.image.colorspace_settings.name = "Non-Color"
        nt.links.new(mp.outputs["Vector"], tr.inputs["Vector"])
        ml = nt.nodes.new("ShaderNodeMath")
        ml.operation = "MULTIPLY"
        ml.use_clamp = True
        ml.inputs[1].default_value = rough_mult
        nt.links.new(tr.outputs["Color"], ml.inputs[0])
        nt.links.new(ml.outputs["Value"], bsdf.inputs["Roughness"])
    if "nor_gl" in tinfo:
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = bpy.data.images.load(str(ROOT / tinfo["nor_gl"]), check_existing=True)
        tn.image.colorspace_settings.name = "Non-Color"
        nt.links.new(mp.outputs["Vector"], tn.inputs["Vector"])
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = normal_strength
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_emissive_mat(name: str, rgb: tuple[float, float, float], strength: float = 12.0) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Emission Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Emission Strength"].default_value = strength
    bsdf.inputs["Roughness"].default_value = 0.2
    return mat


def add_ground_plane(
    name: str,
    size_x: float,
    size_y: float,
    center_y: float,
    mat: bpy.types.Material,
    subdiv: int = 32,
    rough_amp: float = 0.0,
    corridor_flat_half_w: float = 3.2,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=subdiv, y_segments=subdiv, size=0.5)
    for v in bm.verts:
        v.co.x *= size_x
        v.co.y = v.co.y * size_y + center_y
        if rough_amp > 0.0 and abs(v.co.x) > corridor_flat_half_w:
            t = min(1.0, (abs(v.co.x) - corridor_flat_half_w) / 6.0)
            undul = (
                math.sin(v.co.x * 0.42 + v.co.y * 0.25) * 0.55
                + math.cos(v.co.x * 0.19 - v.co.y * 0.37) * 0.45
            )
            v.co.z = t * t * rough_amp * (0.65 + 0.5 * undul)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    # Planar UV
    uv_layer = mesh.uv_layers.new(name="UVMap").data
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            co = mesh.vertices[mesh.loops[li].vertex_index].co
            uv_layer[li].uv = (co.x / 6.0, co.y / 6.0)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))

    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def add_box(
    name: str,
    size: tuple[float, float, float],
    loc: tuple[float, float, float],
    rot_deg: tuple[float, float, float],
    mat: bpy.types.Material,
    bevel: float = 0.03,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=2, affect="EDGES", clamp_overlap=True)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    uv_layer = mesh.uv_layers.new(name="UVMap").data
    for poly in mesh.polygons:
        n = poly.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for li in poly.loop_indices:
            v = mesh.vertices[mesh.loops[li].vertex_index].co
            if az >= ax and az >= ay:
                uv_layer[li].uv = (v.x * 0.35, v.y * 0.35)
            elif ax >= ay and ax >= az:
                uv_layer[li].uv = (v.y * 0.35, v.z * 0.35)
            else:
                uv_layer[li].uv = (v.x * 0.35, v.z * 0.35)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(loc)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
    obj.data.materials.append(mat)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def add_light(
    name: str,
    ltype: str,
    loc: tuple[float, float, float],
    rot_deg: tuple[float, float, float],
    energy: float,
    color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    size: float = 1.0,
) -> bpy.types.Object:
    ld = bpy.data.lights.new(name, type=ltype)
    ld.energy = energy
    ld.color = color
    if ltype == "AREA":
        ld.size = size
    elif ltype == "SUN":
        ld.angle = math.radians(size)
    elif ltype == "POINT":
        ld.shadow_soft_size = size
    elif ltype == "SPOT":
        ld.spot_size = math.radians(78.0)
        ld.spot_blend = 0.45
        ld.shadow_soft_size = size
    obj = bpy.data.objects.new(name, ld)
    obj.location = Vector(loc)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
    bpy.context.scene.collection.objects.link(obj)
    return obj


_MODEL_PROTO_CACHE: dict[str, list[bpy.types.Object]] = {}


def clear_proto_cache() -> None:
    _MODEL_PROTO_CACHE.clear()


def _select_hero_meshes(model_id: str, objs: list[bpy.types.Object], name_hint: str | None = None) -> list[bpy.types.Object]:
    """Filter Poly Haven multi-LOD or multi-item asset sheets down to a single clean hero asset."""
    if not objs:
        return []
    # 1. Strip lower LOD duplicates (_LOD1.._LOD5) if any LOD0 or base mesh exists
    non_low_lod = [
        o for o in objs if not any(tag in o.name.upper() for tag in ("_LOD1", "_LOD2", "_LOD3", "_LOD4", "_LOD5"))
    ]
    pool = non_low_lod if non_low_lod else objs

    # 2. If caller passed an explicit substring hint (e.g. 'wall_walkway_straight_01' or 'rock01')
    if name_hint:
        matched = [o for o in pool if name_hint.lower() in o.name.lower()]
        if matched:
            return matched

    # 3. For trees with separate twig scatter templates, keep the main assembled tree object(s)
    if "fir_" in model_id:
        no_twigs = [o for o in pool if "twig" not in o.name.lower()]
        if no_twigs:
            # Pick the tallest main tree object (or all overlapping parts of it)
            no_twigs.sort(key=lambda o: max(v[2] for v in o.bound_box) - min(v[2] for v in o.bound_box), reverse=True)
            return [no_twigs[0]]

    # 4. If multiple objects are spread far apart like a kit sheet (total span > 3x single max object span),
    # pick only the largest/most prominent single hero piece
    if len(pool) > 1:
        def obj_span(o: bpy.types.Object) -> float:
            pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
            return max(
                max(p.x for p in pts) - min(p.x for p in pts),
                max(p.y for p in pts) - min(p.y for p in pts),
                max(p.z for p in pts) - min(p.z for p in pts),
            )
        all_pts = [o.matrix_world @ Vector(c) for o in pool for c in o.bound_box]
        tot_span = max(
            max(p.x for p in all_pts) - min(p.x for p in all_pts),
            max(p.y for p in all_pts) - min(p.y for p in all_pts),
        )
        max_single = max(obj_span(o) for o in pool)
        if tot_span > max(3.5, 2.2 * max_single):
            # Pick hero object with largest volume / bounding span
            pool_sorted = sorted(pool, key=obj_span, reverse=True)
            return [pool_sorted[0]]
    return pool


def place_ph_model(
    manifest: dict,
    model_id: str,
    loc: tuple[float, float, float],
    rot_z_deg: float = 0.0,
    scale: float = 1.0,
    target_height: float | None = None,
    name_hint: str | None = None,
) -> bpy.types.Object | None:
    """Append a real Poly Haven CC0 photogrammetry `.blend` or `.gltf` model (with full PBR materials),
    filter out LOD1+ / kit sheets, normalize pivot to bottom-center, and instantiate flush at `loc`.
    """
    rel = manifest["models"].get(model_id)
    if not rel:
        return None
    asset_path = ROOT / rel
    if not asset_path.exists():
        return None

    cache_key = f"{model_id}:{name_hint or ''}"
    if cache_key not in _MODEL_PROTO_CACHE:
        before = set(bpy.data.objects)
        if asset_path.suffix.lower() in (".gltf", ".glb"):
            bpy.ops.import_scene.gltf(filepath=str(asset_path))
            loaded_all = list(set(bpy.data.objects) - before)
        else:
            with bpy.data.libraries.load(str(asset_path), link=False) as (data_from, data_to):
                data_to.objects = list(data_from.objects)
            loaded_all = [o for o in data_to.objects if o is not None]
            for o in loaded_all:
                if o.name not in bpy.context.scene.collection.objects:
                    bpy.context.scene.collection.objects.link(o)

        bpy.context.view_layer.update()
        mesh_objs = [o for o in loaded_all if o.type == "MESH" and len(o.data.vertices) > 0]
        selected = _select_hero_meshes(model_id, mesh_objs, name_hint=name_hint)

        # Cleanly remove unselected objects from this import
        sel_set = set(selected)
        for o in loaded_all:
            if o not in sel_set and o.name in bpy.data.objects:
                bpy.data.objects.remove(o, do_unlink=True)
        if not selected:
            return None

        all_pts = [o.matrix_world @ Vector(c) for o in selected for c in o.bound_box]
        min_v = Vector((min(p.x for p in all_pts), min(p.y for p in all_pts), min(p.z for p in all_pts)))
        max_v = Vector((max(p.x for p in all_pts), max(p.y for p in all_pts), max(p.z for p in all_pts)))
        bottom_center = Vector(((min_v.x + max_v.x) * 0.5, (min_v.y + max_v.y) * 0.5, min_v.z))
        height = max(max_v.z - min_v.z, 0.05)

        proto_col = bpy.data.collections.get("_Protos") or bpy.data.collections.new("_Protos")
        if proto_col.name not in bpy.context.scene.collection.children:
            bpy.context.scene.collection.children.link(proto_col)
        proto_col.hide_render = True
        proto_col.hide_viewport = True

        norm_objs = []
        for o in selected:
            for col in list(o.users_collection):
                col.objects.unlink(o)
            proto_col.objects.link(o)
            m_bake = Matrix_Translation(-bottom_center) @ o.matrix_world
            o.parent = None
            o.data = o.data.copy()
            o.data.transform(m_bake)
            o.matrix_world.identity()
            o["_ph_height"] = height
            norm_objs.append(o)
        _MODEL_PROTO_CACHE[cache_key] = norm_objs

    protos = _MODEL_PROTO_CACHE[cache_key]
    proto_h = float(protos[0].get("_ph_height", 1.0))
    final_scale = (target_height / max(proto_h, 0.05)) if target_height is not None else scale

    holder = bpy.data.objects.new(f"PH_{model_id}", None)
    holder.location = Vector(loc)
    holder.rotation_euler = Euler((0.0, 0.0, math.radians(rot_z_deg)), "XYZ")
    holder.scale = Vector((final_scale, final_scale, final_scale))
    bpy.context.scene.collection.objects.link(holder)

    for po in protos:
        inst = bpy.data.objects.new(f"{model_id}_inst", po.data)
        inst.parent = holder
        bpy.context.scene.collection.objects.link(inst)
    return holder


def Matrix_Translation(v: Vector):
    from mathutils import Matrix
    return Matrix.Translation(v)


def render_rgb_and_metric_depth(level_id: str) -> dict:
    """Render 832x464 RGB PNG + exact 32-bit OpenEXR Z-depth -> float16 metric `*_depth.npy`,
    plus copy thumbnail into `client/public/levels/` and save depth preview for inspection.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CLIENT_LVL_DIR.mkdir(parents=True, exist_ok=True)
    PREV_DIR.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    scene.view_layers[0].use_pass_z = True
    scene.view_layers[0].use_pass_mist = True
    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()

    rl = nt.nodes.new("CompositorNodeRLayers")
    comp = nt.nodes.new("CompositorNodeComposite")

    mist_strength = float(scene.get("_mist_strength", 0.0))
    mist_color = list(scene.get("_mist_color", [0.75, 0.60, 0.48]))
    if mist_strength > 0.001:
        mul = nt.nodes.new("CompositorNodeMath")
        mul.operation = "MULTIPLY"
        mul.use_clamp = True
        mul.inputs[1].default_value = mist_strength
        nt.links.new(rl.outputs["Mist"], mul.inputs[0])

        mix = nt.nodes.new("CompositorNodeMixRGB")
        mix.blend_type = "MIX"
        mix.inputs[2].default_value = (mist_color[0], mist_color[1], mist_color[2], 1.0)
        nt.links.new(mul.outputs["Value"], mix.inputs["Fac"])
        nt.links.new(rl.outputs["Image"], mix.inputs[1])
        nt.links.new(mix.outputs["Image"], comp.inputs["Image"])
    else:
        nt.links.new(rl.outputs["Image"], comp.inputs["Image"])

    exr_dir = PREV_DIR / f"{level_id}_exr"
    if exr_dir.exists():
        shutil.rmtree(exr_dir)
    exr_dir.mkdir(parents=True, exist_ok=True)

    fout = nt.nodes.new("CompositorNodeOutputFile")
    fout.base_path = str(exr_dir)
    fout.format.file_format = "OPEN_EXR"
    fout.format.color_depth = "32"
    fout.format.color_mode = "RGBA"
    fout.file_slots[0].path = "depth_"
    nt.links.new(rl.outputs["Depth"], fout.inputs[0])

    png_path = OUT_DIR / f"{level_id}.png"
    scene.render.filepath = str(png_path)
    bpy.ops.render.render(write_still=True)

    # Read exact 32-bit float Z-depth from OpenEXR
    exr_files = sorted(exr_dir.glob("depth_*.exr"))
    if not exr_files:
        raise RuntimeError(f"Depth EXR not generated for {level_id}")
    d_img = bpy.data.images.load(str(exr_files[0]), check_existing=False)
    pix = np.array(d_img.pixels[:], dtype=np.float32).reshape((H, W, 4))
    # Flip vertically from Blender bottom-up -> OpenCV top-down
    depth_m = pix[::-1, :, 0].copy()
    bpy.data.images.remove(d_img)

    # Mask sky / far background (>= 350 m or non-finite) to 0.0 per server/recon_3d.py contract
    invalid = (~np.isfinite(depth_m)) | (depth_m <= 0.05) | (depth_m >= 350.0)
    depth_m[invalid] = 0.0

    # Save compact float16 metric depth .npy (~750 KB, mm/cm precision across 0.2..150 m, decoded cleanly by ws_server.py)
    depth_path = OUT_DIR / f"{level_id}_depth.npy"
    np.save(depth_path, depth_m.astype(np.float16))

    # Copy PNG thumbnail into client/public/levels/ so the frontend Level Selector loads real renders
    shutil.copy2(png_path, CLIENT_LVL_DIR / f"{level_id}.png")

    # Save false-color depth visualization for our visual audit
    vis = np.zeros((H, W, 3), dtype=np.uint8)
    valid = depth_m > 0.05
    if valid.any():
        d_log = np.log1p(np.clip(depth_m, 0.0, 60.0)) / math.log1p(60.0)
        # Warm near (red/yellow) -> cool far (cyan/blue), black for sky
        r = np.clip(1.6 - 2.2 * d_log, 0.0, 1.0)
        g = np.clip(1.0 - np.abs(d_log - 0.45) * 2.2, 0.0, 1.0)
        b = np.clip(2.0 * d_log - 0.35, 0.0, 1.0)
        vis[..., 0] = (r * 255).astype(np.uint8)
        vis[..., 1] = (g * 255).astype(np.uint8)
        vis[..., 2] = (b * 255).astype(np.uint8)
        vis[~valid] = (10, 14, 24)
    # Write depth vis via Blender image API (no Pillow needed inside Blender's bundled Python)
    vis_img = bpy.data.images.new("DepthVis", width=W, height=H, alpha=False)
    rgba = np.ones((H, W, 4), dtype=np.float32)
    rgba[..., :3] = vis[::-1].astype(np.float32) / 255.0
    vis_img.pixels.foreach_set(rgba.ravel())
    vis_img.filepath_raw = str(PREV_DIR / f"{level_id}_depth_vis.png")
    vis_img.file_format = "PNG"
    vis_img.save()
    bpy.data.images.remove(vis_img)

    valid_vals = depth_m[valid]
    return {
        "level_id": level_id,
        "png_kb": round(png_path.stat().st_size / 1024.0, 1),
        "depth_kb": round(depth_path.stat().st_size / 1024.0, 1),
        "valid_geom_pct": round(float(valid.mean()) * 100.0, 1),
        "sky_pct": round((1.0 - float(valid.mean())) * 100.0, 1),
        "depth_p10_m": round(float(np.percentile(valid_vals, 10)), 2) if valid_vals.size else 0.0,
        "depth_p50_m": round(float(np.percentile(valid_vals, 50)), 2) if valid_vals.size else 0.0,
        "depth_p90_m": round(float(np.percentile(valid_vals, 90)), 2) if valid_vals.size else 0.0,
    }


def write_level_yaml(spec: dict) -> None:
    lid = spec["session_id"]
    lines = [
        f"# {lid}.yaml — {spec['title']}",
        "# Generated via Blender 4.2 Cycles GPU + Poly Haven CC0 assets (strict 832x464, hFOV=90 deg)",
        "# Protocol alignment: docs/protocol.md v0.2",
        "",
        f"session_id: {lid}",
        f'title: "{spec["title"]}"',
        f'subtitle: "{spec["subtitle"]}"',
        'size: "832x464"',
        "fps: 16",
        "num_frames: 16",
        "num_inference_steps: 4",
        "guidance_scale: 1.0",
        "enable_3d_map: true",
        "",
        f"first_frame: assets/first_frames/{lid}.png",
        f"first_depth_m: assets/first_frames/{lid}_depth.npy",
        f'client_preview: "/levels/{lid}.png"',
        "",
        "camera_intrinsics:",
        "  width: 832",
        "  height: 464",
        "  hfov_deg: 90.0",
        "  vfov_deg: 58.7",
        "  cam_height_m: 2.0",
        "  roll_deg: 0.0",
        "  pitch_deg: 0.0",
        "",
        "prompt: >-",
        f"  {spec['prompt']}",
        "",
        "stage_prompts:",
    ]
    for sp in spec["stage_prompts"]:
        lines.append(f'  - "{sp}"')
    lines += [
        "",
        "gameplay:",
        f"  hp_max: {spec['gameplay']['hp_max']}",
        f"  time_limit_s: {spec['gameplay']['time_limit_s']}",
        f"  collision_risk_threshold: {spec['gameplay']['collision_risk_threshold']}",
        f"  damage_per_hit: {spec['gameplay']['damage_per_hit']}",
        f"  damage_cooldown_s: {spec['gameplay']['damage_cooldown_s']}",
        f"  artifacts_total: {spec['gameplay']['artifacts_total']}",
        f"  scan_cooldown_s: {spec['gameplay']['scan_cooldown_s']}",
        f"  exploration_thresholds: {spec['gameplay']['exploration_thresholds']}",
        "  beacon_labels:",
    ]
    for lbl in spec["beacon_labels"]:
        lines.append(f'    - "{lbl}"')
    lines.append("")
    (OUT_DIR / f"{lid}.yaml").write_text("\n".join(lines), encoding="utf-8")


# ==============================================================================
# 5 Distinct AAA Photorealistic Blender Cycles Scenes
# ==============================================================================

def build_level_01_dusk_ruins(manifest: dict) -> dict:
    reset_scene(samples=64)
    clear_proto_cache()
    setup_camera()
    setup_hdri_world(
        manifest["hdris"]["aarfontein_dusk"],
        strength=1.15,
        rot_z_deg=25.0,
        mist_strength=0.28,
        mist_color=(0.76, 0.42, 0.24),
        mist_start=14.0,
        mist_depth=80.0,
    )

    ground_mat = make_pbr_mat(manifest, "DuskGround", "aerial_rocks_04", uv_scale=1.6, rough_mult=0.95, tint=(1.0, 0.78, 0.62), tint_fac=0.25)
    stone_mat = make_pbr_mat(manifest, "RuinStone", "rustic_stone_wall", uv_scale=1.2, rough_mult=0.92, tint=(0.95, 0.78, 0.65), tint_fac=0.28)
    cyan_glow = make_emissive_mat("AlienBeaconGlow", (0.15, 0.88, 1.0), strength=18.0)

    add_ground_plane("CanyonFloor", 90.0, 120.0, 46.0, ground_mat, subdiv=48, rough_amp=1.8, corridor_flat_half_w=4.0)

    # Low warm directional sunset key light raking across canyon stones
    add_light("SunsetSun", "SUN", (20, 10, 14), (72, 0, -48), energy=4.5, color=(1.0, 0.60, 0.32), size=2.2)

    # Towering canyon cliffs framing left & right (keep solid outer faces turned inward, zero hollow overhangs!)
    place_ph_model(manifest, "namaqualand_cliff_01", (-14.5, 18.0, -0.6), rot_z_deg=35, target_height=13.5)
    place_ph_model(manifest, "namaqualand_cliff_01", (16.5, 22.0, -0.6), rot_z_deg=10, target_height=14.0)
    place_ph_model(manifest, "namaqualand_boulder_04", (-13.0, 34.0, -0.5), rot_z_deg=25, target_height=10.0)
    place_ph_model(manifest, "namaqualand_boulder_03", (14.0, 36.0, -0.5), rot_z_deg=-30, target_height=11.0)
    place_ph_model(manifest, "namaqualand_cliff_01", (2.0, 62.0, -1.0), rot_z_deg=80, target_height=19.0)

    # Ancient fort ruins & weathered monolith columns along the passable path
    place_ph_model(manifest, "modular_fort_01", (-7.4, 12.0, -0.1), rot_z_deg=82, target_height=4.8)
    place_ph_model(manifest, "modular_fort_01", (7.4, 14.0, -0.1), rot_z_deg=-95, target_height=5.0)

    # Flanking carved stone pillars + subtle alien cyan energy strips (visual depth & landmark cues)
    for side in (-1, 1):
        for py, ph in ((8.5, 5.2), (16.5, 6.0), (24.5, 6.8)):
            px = side * (4.4 + 0.04 * py)
            add_box(f"RuinPillar_{side}_{py}", (1.15, 1.15, ph), (px, py, ph * 0.5 - 0.1), (0, side * 2.5, side * 8), stone_mat, bevel=0.06)
            add_box(f"RuinCap_{side}_{py}", (1.45, 1.45, 0.45), (px, py, ph - 0.15), (0, side * 2.5, side * 8), stone_mat, bevel=0.05)
            add_box(f"RuneStrip_{side}_{py}", (0.10, 0.10, ph * 0.55), (px - side * 0.56, py - 0.42, ph * 0.45), (0, side * 2.5, 0), cyan_glow, bevel=0.01)

    # Distant ruined monolith gate at y=30m drawing the player down the valley
    add_box("GatePillarL", (1.6, 1.6, 8.5), (-3.8, 30.0, 4.1), (0, 0, 5), stone_mat, bevel=0.08)
    add_box("GatePillarR", (1.6, 1.6, 8.5), (3.8, 30.0, 4.1), (0, 0, -5), stone_mat, bevel=0.08)
    add_box("GateLintel", (10.2, 2.0, 1.5), (0.0, 30.0, 8.6), (0, 0, 0), stone_mat, bevel=0.08)
    add_box("GateCoreBeacon", (0.28, 0.28, 5.8), (0.0, 31.5, 3.8), (0, 0, 0), cyan_glow, bevel=0.02)
    add_light("BeaconLight", "POINT", (0.0, 29.5, 3.8), (0, 0, 0), energy=1200.0, color=(0.18, 0.88, 1.0), size=0.8)

    # Foreground/midground photogrammetry boulders for crisp parallax during 1.0s intro sweep
    place_ph_model(manifest, "namaqualand_boulder_02", (-5.0, 5.5, -0.05), rot_z_deg=35, target_height=1.6)
    place_ph_model(manifest, "namaqualand_boulder_03", (5.2, 6.4, -0.05), rot_z_deg=-40, target_height=1.7)
    place_ph_model(manifest, "boulder_01", (-6.2, 21.0, -0.05), rot_z_deg=110, target_height=2.2)
    place_ph_model(manifest, "namaqualand_boulder_04", (6.2, 22.0, -0.05), rot_z_deg=-70, target_height=2.3)

    return {
        "session_id": "level_01_dusk_ruins",
        "title": "Dusk Canyon Ruins",
        "subtitle": "Alien sunset canyon with monolith archway & glowing beacons",
        "prompt": (
            "First-person view moving through an ancient alien sandstone canyon at golden dusk, "
            "weathered carved stone pillars with faint cyan energy runes flanking a clear rocky path, "
            "towering canyon cliffs, warm volumetric sunset mist, photorealistic game footage, no HUD, no characters."
        ),
        "stage_prompts": [
            "Golden dust storm rises through the ancient canyon, cyan monolith runes brighten intensely.",
            "Dusk deepens into violet twilight as ancient energy beams arc between the canyon stone pillars.",
        ],
        "gameplay": {
            "hp_max": 100, "time_limit_s": 180, "collision_risk_threshold": 0.56,
            "damage_per_hit": 12, "damage_cooldown_s": 1.2, "artifacts_total": 3,
            "scan_cooldown_s": 3.0, "exploration_thresholds": [0.18, 0.36, 0.55],
        },
        "beacon_labels": ["Cyan Monolith Shard", "Solar Canyon Core", "Archway Resonance Seal"],
    }


def build_level_02_industrial_corridor(manifest: dict) -> dict:
    reset_scene(samples=64)
    clear_proto_cache()
    setup_camera()
    setup_hdri_world(manifest["hdris"]["abandoned_hopper_terminal_01"], strength=0.45, rot_z_deg=0.0)

    floor_mat = make_pbr_mat(manifest, "IndFloor", "asphalt_02", uv_scale=1.6, rough_mult=0.68, tint=(0.75, 0.78, 0.82), tint_fac=0.25)
    wall_mat = make_pbr_mat(manifest, "IndWall", "concrete_block_wall", uv_scale=1.2, rough_mult=0.88, tint=(0.72, 0.78, 0.84), tint_fac=0.32)
    steel_mat = make_pbr_mat(manifest, "IndSteel", "metal_plate_02", uv_scale=1.6, rough_mult=0.58, tint=(0.36, 0.42, 0.48), tint_fac=0.45)
    amber_emit = make_emissive_mat("AmberBeacon", (1.0, 0.56, 0.14), strength=14.0)
    cool_emit = make_emissive_mat("CoolFixture", (0.76, 0.92, 1.0), strength=18.0)

    # Tight enclosed industrial corridor: width=6.4 m, height=4.8 m, length=34 m (ideal for metric depth & collision!)
    add_ground_plane("CorrFloor", 8.0, 40.0, 16.0, floor_mat, subdiv=8)
    add_box("CorrCeiling", (8.0, 40.0, 0.4), (0.0, 16.0, 5.0), (0, 0, 0), wall_mat, bevel=0.0)
    add_box("CorrWallL", (0.5, 40.0, 5.4), (-3.45, 16.0, 2.5), (0, 0, 0), wall_mat, bevel=0.0)
    add_box("CorrWallR", (0.5, 40.0, 5.4), (3.45, 16.0, 2.5), (0, 0, 0), wall_mat, bevel=0.0)
    # Far heavy blast bulkhead at y=28 m (gives finite metric wall depth everywhere!)
    add_box("FarBulkhead", (7.4, 0.8, 5.4), (0.0, 28.5, 2.5), (0, 0, 0), steel_mat, bevel=0.05)
    add_box("BulkheadDoorFrameL", (0.7, 1.0, 4.0), (-1.8, 28.0, 2.0), (0, 0, 0), wall_mat, bevel=0.04)
    add_box("BulkheadDoorFrameR", (0.7, 1.0, 4.0), (1.8, 28.0, 2.0), (0, 0, 0), wall_mat, bevel=0.04)
    add_box("BulkheadHazardBar", (3.2, 0.12, 0.18), (0.0, 27.95, 3.85), (0, 0, 0), amber_emit, bevel=0.01)

    # Structural steel ribs & overhead industrial lamps every 4.5 m
    for idx, y in enumerate((3.5, 8.0, 12.5, 17.0, 21.5, 26.0)):
        add_box(f"RibL_{idx}", (0.42, 0.42, 4.8), (-3.05, y, 2.4), (0, 0, 0), steel_mat, bevel=0.03)
        add_box(f"RibR_{idx}", (0.42, 0.42, 4.8), (3.05, y, 2.4), (0, 0, 0), steel_mat, bevel=0.03)
        add_box(f"RibTop_{idx}", (6.5, 0.42, 0.36), (0.0, y, 4.65), (0, 0, 0), steel_mat, bevel=0.03)
        add_box(f"LightStrip_{idx}", (1.8, 0.18, 0.08), (0.0, y + 1.5, 4.72), (0, 0, 0), cool_emit if idx % 2 == 0 else amber_emit, bevel=0.01)
        lcol = (0.78, 0.92, 1.0) if idx % 2 == 0 else (1.0, 0.66, 0.32)
        add_light(f"BayLight_{idx}", "AREA", (0.0, y + 1.5, 4.45), (0, 0, 0), energy=220.0, color=lcol, size=1.4)

    # Real scanned Poly Haven industrial pipes, barrels, barriers, crates, generator along flanks (clear central 3.6m lane!)
    place_ph_model(manifest, "modular_industrial_pipes_01", (-2.75, 9.0, 0.0), rot_z_deg=90, target_height=3.2)
    place_ph_model(manifest, "modular_industrial_pipes_01", (2.75, 15.0, 0.0), rot_z_deg=-90, target_height=3.2)
    place_ph_model(manifest, "concrete_road_barrier", (-2.35, 6.2, 0.0), rot_z_deg=88, target_height=1.05)
    place_ph_model(manifest, "concrete_road_barrier", (2.35, 11.2, 0.0), rot_z_deg=-85, target_height=1.05)
    place_ph_model(manifest, "Barrel_01", (-2.45, 4.6, 0.0), rot_z_deg=20, target_height=0.95)
    place_ph_model(manifest, "Barrel_02", (-1.95, 5.1, 0.0), rot_z_deg=65, target_height=0.95)
    place_ph_model(manifest, "old_military_crate", (2.45, 6.8, 0.0), rot_z_deg=90, target_height=0.80, name_hint="crate")
    place_ph_model(manifest, "portable_generator", (-2.25, 14.2, 0.0), rot_z_deg=75, target_height=1.25)
    place_ph_model(manifest, "Barrel_01", (2.35, 17.5, 0.0), rot_z_deg=110, target_height=0.95)
    place_ph_model(manifest, "concrete_road_barrier_02", (-2.1, 20.5, 0.0), rot_z_deg=75, target_height=1.05)
    place_ph_model(manifest, "Barrel_02", (2.15, 22.8, 0.0), rot_z_deg=25, target_height=0.98)

    return {
        "session_id": "level_02_industrial_corridor",
        "title": "IMC Industrial Corridor",
        "subtitle": "Tight heavy-steel hangar corridor (also calibrated collision & metric-depth fixture)",
        "prompt": (
            "First-person view advancing down a weathered abandoned sci-fi industrial concrete corridor, "
            "heavy steel ceiling ribs, industrial pipes, military crates, rusted barrels, concrete barriers, "
            "alternating cool white and amber overhead bay lights, realistic PBR game engine lighting, no HUD."
        ),
        "stage_prompts": [
            "Emergency red-amber warning strobes activate down the industrial corridor, steam vents from side pipes.",
            "Heavy blast doors ahead unlock with bright cyan maintenance floodlights illuminating the hangar bay.",
        ],
        "gameplay": {
            "hp_max": 100, "time_limit_s": 150, "collision_risk_threshold": 0.52,
            "damage_per_hit": 15, "damage_cooldown_s": 1.0, "artifacts_total": 3,
            "scan_cooldown_s": 2.5, "exploration_thresholds": [0.16, 0.34, 0.52],
        },
        "beacon_labels": ["Reactor Relay Node", "Hydraulic Conduit Key", "Blast Bulkhead Override"],
    }


def build_level_03_frontier_outpost(manifest: dict) -> dict:
    reset_scene(samples=64)
    clear_proto_cache()
    setup_camera()
    setup_hdri_world(manifest["hdris"]["aarfontein_dirt_road"], strength=1.25, rot_z_deg=-40.0)

    sand_mat = make_pbr_mat(manifest, "DesertSand", "aerial_sand", uv_scale=1.8, rough_mult=0.95)
    road_mat = make_pbr_mat(manifest, "OutpostRoad", "gravel_concrete", uv_scale=1.4, rough_mult=0.88)
    bunker_mat = make_pbr_mat(manifest, "BunkerConcrete", "concrete_block_wall", uv_scale=1.1, rough_mult=0.86, tint=(0.88, 0.84, 0.76), tint_fac=0.32)
    steel_mat = make_pbr_mat(manifest, "OutpostSteel", "metal_plate_02", uv_scale=1.6, rough_mult=0.58, tint=(0.38, 0.44, 0.50), tint_fac=0.45)

    add_ground_plane("DesertTerrain", 110.0, 130.0, 50.0, sand_mat, subdiv=40, rough_amp=1.4, corridor_flat_half_w=7.0)
    add_box("ConvoyApron", (8.2, 60.0, 0.08), (0.0, 26.0, 0.01), (0, 0, 0), road_mat, bevel=0.02)

    # Strong crisp midday directional desert sun casting sharp high-contrast shadows
    add_light("DesertSun", "SUN", (-15, 5, 25), (46, 0, 38), energy=5.8, color=(1.0, 0.94, 0.84), size=1.0)

    # Concrete military outpost structures & dark-steel comms tower framing the courtyard
    add_box("BunkerLeft", (5.5, 9.0, 3.8), (-8.2, 16.0, 1.9), (0, 0, 4), bunker_mat, bevel=0.06)
    add_box("BunkerLeftRoof", (6.0, 9.6, 0.45), (-8.2, 16.0, 4.0), (0, 0, 4), steel_mat, bevel=0.04)
    add_box("BunkerRight", (5.0, 7.5, 3.4), (8.0, 21.0, 1.7), (0, 0, -6), bunker_mat, bevel=0.06)
    add_box("BunkerRightRoof", (5.5, 8.0, 0.42), (8.0, 21.0, 3.6), (0, 0, -6), steel_mat, bevel=0.04)
    add_box("CommsTowerBase", (2.6, 2.6, 9.5), (9.5, 27.0, 4.75), (0, 0, -10), steel_mat, bevel=0.05)
    add_box("CommsAntenna", (0.25, 0.25, 5.5), (9.5, 27.0, 12.0), (0, 0, 0), steel_mat, bevel=0.02)

    # Real Poly Haven military checkpoints, crates, barrels, generators, boulders & distant solid mesas (no hollow coastal cliff!)
    place_ph_model(manifest, "concrete_road_barrier", (-4.6, 7.0, 0.0), rot_z_deg=85, target_height=1.1)
    place_ph_model(manifest, "concrete_road_barrier_02", (4.6, 7.5, 0.0), rot_z_deg=-82, target_height=1.1)
    place_ph_model(manifest, "modular_fort_01", (-11.0, 28.0, -0.1), rot_z_deg=70, target_height=5.2)
    place_ph_model(manifest, "old_military_crate", (-4.8, 5.2, 0.0), rot_z_deg=22, target_height=0.85, name_hint="crate")
    place_ph_model(manifest, "Barrel_01", (4.7, 5.8, 0.0), rot_z_deg=15, target_height=1.0)
    place_ph_model(manifest, "propane_tank", (5.5, 6.4, 0.0), rot_z_deg=-35, target_height=1.2)
    place_ph_model(manifest, "portable_generator", (-5.2, 22.0, 0.0), rot_z_deg=30, target_height=1.4)
    place_ph_model(manifest, "namaqualand_boulder_04", (-15.0, 38.0, -0.3), rot_z_deg=45, target_height=7.5)
    place_ph_model(manifest, "namaqualand_boulder_03", (18.0, 44.0, -0.3), rot_z_deg=-35, target_height=9.0)
    place_ph_model(manifest, "namaqualand_cliff_01", (-6.0, 62.0, -0.8), rot_z_deg=25, target_height=15.0)
    place_ph_model(manifest, "namaqualand_cliff_01", (16.0, 66.0, -0.8), rot_z_deg=15, target_height=16.0)

    return {
        "session_id": "level_03_frontier_outpost",
        "title": "Frontier Outpost Courtyard",
        "subtitle": "Crisp sunlit desert military base with high-contrast shadows & depth parallax",
        "prompt": (
            "First-person view crossing a bright sunlit desert military outpost courtyard, "
            "concrete bunkers, chain-link fences, military supply crates, fuel barrels, concrete road barriers, "
            "distant arid rock cliffs under crisp high-contrast daylight shadows, photorealistic game footage, no HUD."
        ),
        "stage_prompts": [
            "High desert wind kicks up swirling sunlit dust clouds across the military outpost courtyard.",
            "Late afternoon sun casts long dramatic golden shadows across the frontier bunkers and comms tower.",
        ],
        "gameplay": {
            "hp_max": 100, "time_limit_s": 180, "collision_risk_threshold": 0.58,
            "damage_per_hit": 12, "damage_cooldown_s": 1.2, "artifacts_total": 3,
            "scan_cooldown_s": 3.0, "exploration_thresholds": [0.20, 0.40, 0.60],
        },
        "beacon_labels": ["Outpost Uplink Core", "Supply Depot Cipher", "Comms Tower Relay"],
    }


def build_level_04_overgrown_atrium(manifest: dict) -> dict:
    reset_scene(samples=64)
    clear_proto_cache()
    setup_camera()
    setup_hdri_world(
        manifest["hdris"]["autumn_forest_04"],
        strength=1.10,
        rot_z_deg=60.0,
        mist_strength=0.24,
        mist_color=(0.45, 0.58, 0.48),
        mist_start=12.0,
        mist_depth=65.0,
    )

    forest_mat = make_pbr_mat(manifest, "ForestFloor", "forest_ground_04", uv_scale=1.6, rough_mult=0.95)
    path_mat = make_pbr_mat(manifest, "MossPath", "mossy_cobblestone", uv_scale=1.6, rough_mult=0.82)
    ruin_mat = make_pbr_mat(manifest, "MossRuinStone", "rustic_stone_wall", uv_scale=1.2, rough_mult=0.90, tint=(0.72, 0.85, 0.72), tint_fac=0.30)

    add_ground_plane("ForestTerrain", 95.0, 115.0, 44.0, forest_mat, subdiv=44, rough_amp=1.5, corridor_flat_half_w=3.8)
    add_box("AncientCobbleRoad", (4.8, 52.0, 0.06), (0.0, 22.0, 0.01), (0, 0, 0), path_mat, bevel=0.02)

    add_light("CanopySun", "SUN", (10, 12, 22), (55, 0, -35), energy=3.8, color=(0.92, 1.0, 0.86), size=3.5)

    # Moss-draped stone archway ruins framing the overgrown forest path
    for y in (12.0, 24.0):
        add_box(f"ArchColL_{y}", (1.1, 1.1, 5.2), (-3.8, y, 2.5), (0, 2, 0), ruin_mat, bevel=0.06)
        add_box(f"ArchColR_{y}", (1.1, 1.1, 5.2), (3.8, y, 2.5), (0, -2, 0), ruin_mat, bevel=0.06)
        add_box(f"ArchBeam_{y}", (9.2, 1.3, 0.9), (0.0, y, 5.3), (0, 0, 0), ruin_mat, bevel=0.06)

    # Dense flanking conifers, ferns, mossy boulders, stumps, fallen trunks
    tree_spots = [
        (-6.0, 7.5, 9.5, 15), (6.2, 8.5, 10.2, 80),
        (-7.8, 14.5, 11.5, 140), (7.5, 16.0, 11.0, -50),
        (-5.8, 21.0, 10.5, 45), (6.0, 22.5, 11.8, -120),
        (-9.0, 29.0, 13.0, 20), (8.5, 31.0, 12.5, 190),
        (-3.5, 36.0, 12.0, 65), (4.2, 38.0, 12.8, -30),
    ]
    for tx, ty, th, rot in tree_spots:
        place_ph_model(manifest, "fir_tree_01", (tx, ty, -0.1), rot_z_deg=rot, target_height=th)

    place_ph_model(manifest, "fir_sapling_medium", (-4.4, 5.8, -0.05), rot_z_deg=35, target_height=2.8)
    place_ph_model(manifest, "fir_sapling_medium", (4.5, 6.2, -0.05), rot_z_deg=-60, target_height=3.0)
    place_ph_model(manifest, "rock_moss_set_01", (-3.8, 4.8, -0.05), rot_z_deg=20, target_height=1.2)
    place_ph_model(manifest, "rock_moss_set_02", (3.9, 5.5, -0.05), rot_z_deg=-40, target_height=1.35)
    place_ph_model(manifest, "fern_02", (-3.1, 4.2, 0.0), rot_z_deg=10, target_height=0.85)
    place_ph_model(manifest, "fern_02", (3.2, 4.6, 0.0), rot_z_deg=110, target_height=0.90)
    place_ph_model(manifest, "tree_stump_01", (-4.6, 9.5, -0.05), rot_z_deg=50, target_height=1.1)
    place_ph_model(manifest, "dead_tree_trunk", (5.0, 18.0, -0.05), rot_z_deg=-75, target_height=1.8)
    place_ph_model(manifest, "boulder_01", (-4.8, 17.0, -0.05), rot_z_deg=15, target_height=1.9)

    return {
        "session_id": "level_04_overgrown_atrium",
        "title": "Overgrown Moss Ruins",
        "subtitle": "Lush forest stone trail testing cool-green light coupling & canopy depth",
        "prompt": (
            "First-person view moving along an overgrown mossy cobblestone trail through an ancient conifer forest, "
            "weathered stone ruin archways, mossy boulders, ferns, tall fir trees under soft cool-green dappled forest light, "
            "subtle woodland mist, photorealistic game footage, no HUD, no characters."
        ),
        "stage_prompts": [
            "Cool emerald mist thickens across the forest ruins as golden sunbeams pierce the conifer canopy.",
            "Light rain begins glistening across the mossy cobblestones and ancient stone archways.",
        ],
        "gameplay": {
            "hp_max": 100, "time_limit_s": 180, "collision_risk_threshold": 0.56,
            "damage_per_hit": 12, "damage_cooldown_s": 1.2, "artifacts_total": 3,
            "scan_cooldown_s": 3.0, "exploration_thresholds": [0.18, 0.38, 0.56],
        },
        "beacon_labels": ["Sylvan Moss Relic", "Canopy Sensor Pod", "Ancient Arch Keystone"],
    }


def build_level_05_night_depot(manifest: dict) -> dict:
    reset_scene(samples=64)
    clear_proto_cache()
    setup_camera()

    # Deep clean dark-blue night sky gradient (avoids daytime buildings leaking from street HDRI!)
    world = bpy.data.worlds.new("NightWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    wout = nt.nodes.new("ShaderNodeOutputWorld")
    wbg = nt.nodes.new("ShaderNodeBackground")
    wbg.inputs["Strength"].default_value = 0.65
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.015, 0.035, 0.075, 1.0)
    ramp.color_ramp.elements[1].position = 0.45
    ramp.color_ramp.elements[1].color = (0.004, 0.010, 0.025, 1.0)
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], wbg.inputs["Color"])
    nt.links.new(wbg.outputs["Background"], wout.inputs["Surface"])
    world.mist_settings.use_mist = True
    world.mist_settings.start = 10.0
    world.mist_settings.depth = 65.0
    world.mist_settings.falloff = "QUADRATIC"
    bpy.context.scene["_mist_strength"] = 0.28
    bpy.context.scene["_mist_color"] = [0.02, 0.05, 0.10]

    # Sleek slightly wet reflective dark asphalt road for cyberpunk night specular contrast
    asphalt_mat = make_pbr_mat(manifest, "WetAsphalt", "asphalt_02", uv_scale=1.6, rough_mult=0.40, tint=(0.65, 0.72, 0.82), tint_fac=0.30)
    steel_mat = make_pbr_mat(manifest, "NightSteel", "metal_plate_02", uv_scale=1.5, rough_mult=0.48, tint=(0.24, 0.30, 0.38), tint_fac=0.55)
    wall_mat = make_pbr_mat(manifest, "NightConcrete", "concrete_block_wall", uv_scale=1.2, rough_mult=0.78, tint=(0.42, 0.48, 0.58), tint_fac=0.45)
    cyan_neon = make_emissive_mat("DepotCyanNeon", (0.10, 0.88, 1.0), strength=20.0)
    amber_neon = make_emissive_mat("DepotAmberNeon", (1.0, 0.52, 0.10), strength=20.0)

    add_ground_plane("DepotAsphalt", 60.0, 90.0, 35.0, asphalt_mat, subdiv=16)

    # Flanking depot perimeter walls & overhead dark-steel loading gantries
    add_box("DepotWallL", (0.8, 65.0, 6.5), (-6.8, 28.0, 3.25), (0, 0, 0), wall_mat, bevel=0.03)
    add_box("DepotWallR", (0.8, 65.0, 6.5), (6.8, 28.0, 3.25), (0, 0, 0), wall_mat, bevel=0.03)
    add_box("DepotFarGate", (14.5, 1.0, 7.0), (0.0, 44.0, 3.5), (0, 0, 0), steel_mat, bevel=0.05)
    add_box("FarGateNeonTop", (6.5, 0.18, 0.22), (0.0, 43.4, 5.2), (0, 0, 0), cyan_neon, bevel=0.01)
    add_box("FarGatePillarL", (1.2, 1.4, 6.5), (-3.8, 43.3, 3.25), (0, 0, 0), wall_mat, bevel=0.04)
    add_box("FarGatePillarR", (1.2, 1.4, 6.5), (3.8, 43.3, 3.25), (0, 0, 0), wall_mat, bevel=0.04)

    for idx, y in enumerate((7.5, 16.5, 25.5, 34.5)):
        add_box(f"GantryL_{idx}", (0.55, 0.55, 6.0), (-5.8, y, 3.0), (0, 0, 0), steel_mat, bevel=0.03)
        add_box(f"GantryR_{idx}", (0.55, 0.55, 6.0), (5.8, y, 3.0), (0, 0, 0), steel_mat, bevel=0.03)
        add_box(f"GantryTop_{idx}", (12.2, 0.55, 0.45), (0.0, y, 5.95), (0, 0, 0), steel_mat, bevel=0.03)
        add_box(f"CyanBar_{idx}", (0.14, 0.14, 2.8), (-5.45, y - 0.28, 3.2), (0, 0, 0), cyan_neon, bevel=0.01)
        add_box(f"AmberBar_{idx}", (0.14, 0.14, 2.8), (5.45, y - 0.28, 3.2), (0, 0, 0), amber_neon, bevel=0.01)
        add_light(f"CyanFlood_{idx}", "AREA", (-4.8, y, 4.4), (30, 35, 0), energy=290.0, color=(0.14, 0.85, 1.0), size=1.4)
        add_light(f"AmberFlood_{idx}", "AREA", (4.8, y, 4.4), (30, -35, 0), energy=290.0, color=(1.0, 0.56, 0.16), size=1.4)

    # Real scanned night-depot logistics props (keep center runway wide open)
    place_ph_model(manifest, "concrete_road_barrier", (-4.1, 6.0, 0.0), rot_z_deg=86, target_height=1.05)
    place_ph_model(manifest, "concrete_road_barrier_02", (4.1, 6.8, 0.0), rot_z_deg=-84, target_height=1.05)
    place_ph_model(manifest, "portable_generator", (-4.5, 12.2, 0.0), rot_z_deg=40, target_height=1.35)
    place_ph_model(manifest, "old_military_crate", (4.2, 10.6, 0.0), rot_z_deg=-22, target_height=0.95, name_hint="crate")
    place_ph_model(manifest, "Barrel_02", (-4.2, 18.5, 0.0), rot_z_deg=25, target_height=1.0)
    place_ph_model(manifest, "Barrel_01", (4.3, 20.0, 0.0), rot_z_deg=85, target_height=1.0)
    place_ph_model(manifest, "modular_pipes", (-5.2, 22.0, 0.0), rot_z_deg=90, target_height=2.6)
    place_ph_model(manifest, "concrete_road_barrier", (3.9, 28.0, 0.0), rot_z_deg=-75, target_height=1.05)

    return {
        "session_id": "level_05_night_depot",
        "title": "Night Neon Supply Depot",
        "subtitle": "Dark wet-asphalt cyber depot contrasting coupled vs built-in cockpit lighting",
        "prompt": (
            "First-person view moving through a dark futuristic night-time industrial supply depot, "
            "wet reflective dark asphalt driveway, steel overhead gantries illuminated by cool cyan lights on the left "
            "and warm amber floodlights on the right, concrete barriers, generators, military crates, atmospheric night mist, no HUD."
        ),
        "stage_prompts": [
            "Depot lockdown sirens bathe the wet asphalt in pulsing cyan and amber floodlights through night fog.",
            "Overhead cargo bay floodlights surge to full brightness as mist rolls across the steel gantries.",
        ],
        "gameplay": {
            "hp_max": 100, "time_limit_s": 180, "collision_risk_threshold": 0.56,
            "damage_per_hit": 12, "damage_cooldown_s": 1.2, "artifacts_total": 3,
            "scan_cooldown_s": 3.0, "exploration_thresholds": [0.18, 0.36, 0.55],
        },
        "beacon_labels": ["Depot Power Cell", "Cryo Cargo Transponder", "Gantry Security Key"],
    }


SCENES = {
    "level_01_dusk_ruins": build_level_01_dusk_ruins,
    "level_02_industrial_corridor": build_level_02_industrial_corridor,
    "level_03_frontier_outpost": build_level_03_frontier_outpost,
    "level_04_overgrown_atrium": build_level_04_overgrown_atrium,
    "level_05_night_depot": build_level_05_night_depot,
}


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    only = None
    if "--only" in argv:
        idx = argv.index("--only")
        only = argv[idx + 1] if idx + 1 < len(argv) else None

    targets = [only] if only else list(SCENES.keys())
    summary = []
    for lid in targets:
        print(f"\n========== RENDERING {lid} ==========")
        spec = SCENES[lid](manifest)
        stats = render_rgb_and_metric_depth(lid)
        write_level_yaml(spec)
        summary.append(stats)
        print("[rendered]", json.dumps(stats))

    # Write combined levels index JSON for frontend Level Selector (`client/public/levels/index.json`)
    all_yamls = sorted(OUT_DIR.glob("level_0*.yaml"))
    if len(all_yamls) >= 5 or not only:
        index = []
        for lid, fn in SCENES.items():
            yml = OUT_DIR / f"{lid}.yaml"
            if yml.exists():
                # Lightweight parse without external PyYAML inside Blender Python
                title = lid
                subtitle = ""
                prompt_lines = []
                in_prompt = False
                for line in yml.read_text(encoding="utf-8").splitlines():
                    if line.startswith("title:"):
                        title = line.split(":", 1)[1].strip().strip('"')
                    elif line.startswith("subtitle:"):
                        subtitle = line.split(":", 1)[1].strip().strip('"')
                    elif line.startswith("prompt:"):
                        in_prompt = True
                    elif in_prompt:
                        if line.startswith("  "):
                            prompt_lines.append(line.strip())
                        else:
                            in_prompt = False
                index.append(
                    {
                        "id": lid,
                        "title": title,
                        "subtitle": subtitle,
                        "preview": f"/levels/{lid}.png",
                        "prompt": " ".join(prompt_lines),
                    }
                )
        (CLIENT_LVL_DIR / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")

    print("\n=== ALL 5 SCENES COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
