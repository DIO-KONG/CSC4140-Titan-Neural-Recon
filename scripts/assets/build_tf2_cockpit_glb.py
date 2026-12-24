#!/usr/bin/env python3
"""Build TWO distinct, authentic Titanfall 2 first-person cockpit GLBs (Draco-compressed,
clean aerospace PBR textures, unobstructed center horizon, rigged movable pivots, and
prominent center-console embedded radar mount) inside portable Blender 4.2 LTS.

Outputs:
  1. client/public/models/titan_cockpit_vanguard.glb
       BT-7274 Vanguard — Open Panoramic Recon chassis (authentic Respawn
       `pov_titan_medium_cockpit.mdl` lower console + sculpted militia olive/gunmetal
       aerospace armor, orange Vanguard accents, ~76% crystal-clear center viewport).
  2. client/public/models/titan_cockpit_imc_heavy.glb
       IMC Ogre/Heavy — Armored Canopy chassis (authentic Respawn cockpit console +
       reinforced swept A-pillars, upper optic sensor brow, IMC dark-navy/titanium
       high-specular armor, stronger Homography edge masking, ~68% center viewport).

Shared Three.js camera-local node contract (eye at (0,0,0), looking -Z, +Y up, vFOV=58.7 deg):
  - `Cockpit_Root`
    - `Console_Base`          (authentic TF2 console + chassis armor + footwell seal)
    - `Radar_Screen_Mount`    (unobstructed forward-tilted screen plane for live RadarPass RT)
    - `Joystick_Pivot`        (right-hand tactical flight stick; origin at gimbal center)
    - `Throttle_Pivot`        (left-hand heavy mech throttle; origin at rail pivot)
    - `Status_LEDs`           (mounted collision-risk alert strips)

Usage:
    ./.tools/blender/blender --background --python scripts/assets/build_tf2_cockpit_glb.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache" / "assets"
TF2_OBJ = CACHE / "tf2" / "obj" / "pov_titan_medium_cockpit.obj"
VTF_DIR = CACHE / "tf2" / "vtf"
PH_TEX = CACHE / "polyhaven" / "textures"
OUT_DIR = ROOT / "client" / "public" / "models"
PREV_DIR = CACHE / "previews"


def setup_cycles() -> None:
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
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 832
    scene.render.resolution_y = 464
    scene.render.image_settings.file_format = "PNG"


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_cycles()


def load_image_resized(path: Path, colorspace: str = "sRGB", max_dim: int = 512) -> bpy.types.Image | None:
    if not path.exists():
        return None
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    w, h = img.size[0], img.size[1]
    if w > max_dim or h > max_dim:
        scale = max_dim / max(w, h)
        img.scale(max(1, int(w * scale)), max(1, int(h * scale)))
    try:
        img.pack()
    except Exception:
        pass
    return img


def make_pbr_material(
    name: str,
    tex_id: str,
    tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    tint_strength: float = 0.55,
    metallic_val: float = 0.68,
    roughness_scale: float = 0.72,
    uv_scale: float = 2.6,
    normal_strength: float = 0.45,
) -> bpy.types.Material:
    """Smooth aerospace/military PBR shader using Poly Haven scanned micro-surface maps."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = metallic_val
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (uv_scale, uv_scale, uv_scale)
    nt.links.new(tex_coord.outputs["UV"], mapping.inputs["Vector"])

    tdir = PH_TEX / tex_id
    diff_img = load_image_resized(tdir / f"{tex_id}_diffuse.jpg", "sRGB", max_dim=512)
    nor_img = load_image_resized(tdir / f"{tex_id}_nor_gl.jpg", "Non-Color", max_dim=512)
    rough_img = load_image_resized(tdir / f"{tex_id}_rough.jpg", "Non-Color", max_dim=512)

    if diff_img:
        tex_d = nt.nodes.new("ShaderNodeTexImage")
        tex_d.image = diff_img
        nt.links.new(mapping.outputs["Vector"], tex_d.inputs["Vector"])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MIX"
        mix.inputs["Factor"].default_value = tint_strength
        mix.inputs["B"].default_value = (*tint_rgb, 1.0)
        nt.links.new(tex_d.outputs["Color"], mix.inputs["A"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (*tint_rgb, 1.0)

    if rough_img:
        tex_r = nt.nodes.new("ShaderNodeTexImage")
        tex_r.image = rough_img
        nt.links.new(mapping.outputs["Vector"], tex_r.inputs["Vector"])
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.use_clamp = True
        mul.inputs[1].default_value = roughness_scale
        nt.links.new(tex_r.outputs["Color"], mul.inputs[0])
        nt.links.new(mul.outputs["Value"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = 0.34

    if nor_img:
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = nor_img
        nt.links.new(mapping.outputs["Vector"], tex_n.inputs["Vector"])
        nrm = nt.nodes.new("ShaderNodeNormalMap")
        nrm.inputs["Strength"].default_value = normal_strength
        nt.links.new(tex_n.outputs["Color"], nrm.inputs["Color"])
        nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def make_emissive_material(
    name: str,
    color_rgb: tuple[float, float, float],
    strength: float = 2.2,
    tex_path: Path | None = None,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (
        color_rgb[0] * 0.2,
        color_rgb[1] * 0.2,
        color_rgb[2] * 0.2,
        1.0,
    )
    bsdf.inputs["Roughness"].default_value = 0.16
    bsdf.inputs["Metallic"].default_value = 0.12
    bsdf.inputs["Emission Strength"].default_value = strength
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if tex_path and tex_path.exists():
        img = load_image_resized(tex_path, "sRGB", max_dim=512)
        if img:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = img
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = 0.85
            mix.inputs["B"].default_value = (*color_rgb, 1.0)
            nt.links.new(tex.outputs["Color"], mix.inputs["A"])
            nt.links.new(mix.outputs["Result"], bsdf.inputs["Emission Color"])
            return mat

    bsdf.inputs["Emission Color"].default_value = (*color_rgb, 1.0)
    return mat


def _box_project_uv(obj: bpy.types.Object, scale: float = 2.0) -> None:
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv_layer = mesh.uv_layers.active.data
    for poly in mesh.polygons:
        n = poly.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for li in poly.loop_indices:
            v = mesh.vertices[mesh.loops[li].vertex_index].co
            if az >= ax and az >= ay:
                uv_layer[li].uv = (v.x * scale, v.y * scale)
            elif ax >= ay and ax >= az:
                uv_layer[li].uv = (v.y * scale, v.z * scale)
            else:
                uv_layer[li].uv = (v.x * scale, v.z * scale)


def make_beveled_box(
    name: str,
    size: tuple[float, float, float],
    loc: tuple[float, float, float],
    rot_deg: tuple[float, float, float],
    mat: bpy.types.Material,
    bevel_width: float = 0.008,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    if bevel_width > 0:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=bevel_width,
            segments=2,
            affect="EDGES",
            clamp_overlap=True,
        )
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(loc)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
    obj.data.materials.append(mat)
    bpy.context.scene.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    _box_project_uv(obj, scale=2.2)
    return obj


def make_cylinder_part(
    name: str,
    radius1: float,
    radius2: float,
    depth: float,
    segments: int,
    loc: tuple[float, float, float],
    rot_deg: tuple[float, float, float],
    mat: bpy.types.Material,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius1,
        radius2=radius2,
        depth=depth,
    )
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(loc)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
    obj.data.materials.append(mat)
    bpy.context.scene.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    _box_project_uv(obj, scale=3.2)
    return obj


def import_tf2_cockpit_base(
    root: bpy.types.Object,
    console_mat: bpy.types.Material,
    shell_mat: bpy.types.Material,
    dark_mat: bpy.types.Material,
    eye_src: Vector,
    scale: float,
    pitch_tilt_deg: float = 0.0,
) -> bpy.types.Object:
    """Import authentic Respawn `pov_titan_medium_cockpit.obj`, strip opaque screen wall
    and thin mid-horizon screen gaskets that would cross the pilot's aiming reticle,
    seal the lower footwell bulkhead, and pack cleanly under `Console_Base`.
    """
    bpy.ops.wm.obj_import(filepath=str(TF2_OBJ), forward_axis="Y", up_axis="Z")
    console_base = bpy.data.objects.new("Console_Base", None)
    bpy.context.scene.collection.objects.link(console_base)
    console_base.parent = root

    rot_mat = Euler((math.radians(pitch_tilt_deg), 0.0, 0.0), "XYZ").to_matrix().to_4x4()
    xform = rot_mat @ Matrix.Scale(scale, 4) @ Matrix.Translation(-eye_src)

    for obj in list(bpy.data.objects):
        if obj.type != "MESH" or obj.parent is not None:
            continue
        lname = obj.name.lower()
        if "screen" in lname or "debug" in lname:
            bpy.data.objects.remove(obj, do_unlink=True)
            continue

        obj.data.transform(xform)
        obj.matrix_world = Matrix.Identity(4)

        # Cleanly prune thin floating screen-gasket seams crossing the central aiming horizon
        # while keeping the entire authentic Respawn lower console, cables, side modules & perimeter shell
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        to_del = []
        for f in bm.faces:
            c = f.calc_center_median()
            # Anything floating inside the upper-center clear play window (above console rim)
            if c.y > 0.25 and c.z > -0.205 and c.z < 0.365 and abs(c.x) < 0.72:
                to_del.append(f)
            # Also prune stray hanging gasket ribbons directly in front of the center radar recess
            elif c.y > 0.55 and c.z > -0.26 and abs(c.x) < 0.26:
                to_del.append(f)
        if to_del:
            bmesh.ops.delete(bm, geom=to_del, context="FACES")
        bm.normal_update()
        bm.to_mesh(obj.data)
        bm.free()

        mesh = obj.data
        mesh.polygons.foreach_set("use_smooth", [False] * len(mesh.polygons))
        _box_project_uv(obj, scale=1.8)

        mesh.materials.clear()
        if "console" in lname:
            obj.name = "TF2_Ajax_Console"
            mesh.materials.append(console_mat)
        else:
            obj.name = "TF2_Cockpit_Frame"
            mesh.materials.append(shell_mat)

        obj.parent = console_base

    # Seal lower cockpit footwell so background video never leaks under the pilot's console
    make_beveled_box(
        "Cockpit_Footwell_Bulkhead",
        (1.35, 0.55, 0.14),
        (0.0, 0.72, -0.58),
        (12.0, 0.0, 0.0),
        dark_mat,
        0.008,
        console_base,
    )
    return console_base


def add_movable_controls(
    root: bpy.types.Object,
    armor_mat: bpy.types.Material,
    dark_mat: bpy.types.Material,
    accent_mat: bpy.types.Material,
    led_mat: bpy.types.Material,
    holo_left_mat: bpy.types.Material,
    holo_right_mat: bpy.types.Material,
    variant: str,
) -> None:
    """Attach unobstructed center embedded radar housing (`Radar_Screen_Mount`),
    rigged `Joystick_Pivot`, `Throttle_Pivot`, flanking TF2 holo displays, and `Status_LEDs`.
    """
    # 1. Center Embedded 3D Radar Housing — seated cleanly IN FRONT of the console lip, 100% unobstructed!
    radar_y = 0.65
    radar_z = -0.282
    radar_tilt_x = 24.0  # angled cleanly toward pilot eye at (0,0,0)

    radar_frame = bpy.data.objects.new("Radar_Housing", None)
    radar_frame.location = Vector((0.0, radar_y, radar_z))
    radar_frame.rotation_euler = Euler((math.radians(radar_tilt_x), 0.0, 0.0), "XYZ")
    bpy.context.scene.collection.objects.link(radar_frame)
    radar_frame.parent = root

    # Sleek armored radar console cowl + sun hood
    make_beveled_box("Radar_Backplate", (0.215, 0.032, 0.205), (0.0, 0.016, 0.0), (0, 0, 0), dark_mat, 0.006, radar_frame)
    make_beveled_box("Radar_Pedestal_Support", (0.14, 0.06, 0.08), (0.0, 0.03, -0.11), (-18, 0, 0), dark_mat, 0.005, radar_frame)
    make_beveled_box("Radar_Hood_Top", (0.228, 0.052, 0.012), (0.0, -0.018, 0.104), (-8, 0, 0), armor_mat, 0.003, radar_frame)
    make_beveled_box("Radar_Hood_Bottom", (0.220, 0.030, 0.014), (0.0, -0.008, -0.104), (6, 0, 0), armor_mat, 0.003, radar_frame)
    make_beveled_box("Radar_Hood_L", (0.014, 0.038, 0.205), (-0.110, -0.010, 0.0), (0, 0, 0), armor_mat, 0.003, radar_frame)
    make_beveled_box("Radar_Hood_R", (0.014, 0.038, 0.205), (0.110, -0.010, 0.0), (0, 0, 0), armor_mat, 0.003, radar_frame)

    # Exact screen plane facing -Y (pilot eye at origin), strictly proud of the backplate
    plane_mesh = bpy.data.meshes.new("Radar_Screen_Mount")
    bm = bmesh.new()
    hw, hh = 0.095, 0.095
    v0 = bm.verts.new((-hw, -0.003, -hh))
    v1 = bm.verts.new((hw, -0.003, -hh))
    v2 = bm.verts.new((hw, -0.003, hh))
    v3 = bm.verts.new((-hw, -0.003, hh))
    face = bm.faces.new((v0, v1, v2, v3))
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for loop, uv in zip(face.loops, [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
        loop[uv_layer].uv = uv
    bm.normal_update()
    bm.to_mesh(plane_mesh)
    bm.free()

    radar_plane = bpy.data.objects.new("Radar_Screen_Mount", plane_mesh)
    radar_plane.data.materials.append(
        make_emissive_material("Radar_Screen_Placeholder", (0.08, 0.65, 0.72), 1.3, VTF_DIR / "holo_map_grid.png")
    )
    bpy.context.scene.collection.objects.link(radar_plane)
    radar_plane.parent = radar_frame

    # 2. Right-Hand Tactical Flight/Mech Control Stick (`Joystick_Pivot`)
    stick_base = Vector((0.265, 0.64, -0.405))
    make_cylinder_part("Joystick_Base_Ring", 0.056, 0.042, 0.036, 20, tuple(stick_base), (0, 0, 0), dark_mat, root)
    make_cylinder_part("Joystick_Boot", 0.042, 0.022, 0.036, 16, (stick_base.x, stick_base.y, stick_base.z + 0.026), (0, 0, 0), dark_mat, root)

    stick_pivot = bpy.data.objects.new("Joystick_Pivot", None)
    stick_pivot.location = Vector((stick_base.x, stick_base.y, stick_base.z + 0.028))
    bpy.context.scene.collection.objects.link(stick_pivot)
    stick_pivot.parent = root

    make_cylinder_part("Stick_Shaft", 0.013, 0.011, 0.115, 14, (0.0, 0.0, 0.058), (0, 0, 0), armor_mat, stick_pivot)
    make_beveled_box("Stick_Grip_Lower", (0.034, 0.042, 0.072), (0.0, 0.004, 0.128), (8, 0, 0), dark_mat, 0.007, stick_pivot)
    make_beveled_box("Stick_Grip_Head", (0.048, 0.056, 0.044), (0.0, 0.012, 0.176), (14, 0, 0), armor_mat, 0.008, stick_pivot)
    make_beveled_box("Stick_Thumb_Guard", (0.015, 0.030, 0.030), (-0.024, 0.005, 0.172), (10, -12, 0), accent_mat, 0.003, stick_pivot)
    make_beveled_box("Stick_Trigger", (0.010, 0.024, 0.026), (0.0, 0.038, 0.156), (18, 0, 0), accent_mat, 0.002, stick_pivot)
    make_cylinder_part("Stick_Hat_Switch", 0.009, 0.011, 0.012, 12, (0.0, 0.004, 0.202), (14, 0, 0), led_mat, stick_pivot)

    # 3. Left-Hand Heavy Mech Throttle (`Throttle_Pivot`)
    throt_base = Vector((-0.265, 0.65, -0.405))
    make_beveled_box("Throttle_Rail_Housing", (0.095, 0.155, 0.038), tuple(throt_base), (0, 0, 0), dark_mat, 0.006, root)
    make_beveled_box("Throttle_Detent_L", (0.012, 0.140, 0.016), (throt_base.x - 0.038, throt_base.y, throt_base.z + 0.022), (0, 0, 0), armor_mat, 0.003, root)
    make_beveled_box("Throttle_Detent_R", (0.012, 0.140, 0.016), (throt_base.x + 0.038, throt_base.y, throt_base.z + 0.022), (0, 0, 0), armor_mat, 0.003, root)

    throt_pivot = bpy.data.objects.new("Throttle_Pivot", None)
    throt_pivot.location = Vector((throt_base.x, throt_base.y, throt_base.z + 0.018))
    bpy.context.scene.collection.objects.link(throt_pivot)
    throt_pivot.parent = root

    make_beveled_box("Throttle_Arm_L", (0.014, 0.024, 0.108), (-0.024, 0.0, 0.060), (-10, 0, 0), armor_mat, 0.003, throt_pivot)
    make_beveled_box("Throttle_Arm_R", (0.014, 0.024, 0.108), (0.024, 0.0, 0.060), (-10, 0, 0), armor_mat, 0.003, throt_pivot)
    make_beveled_box("Throttle_T_Handle", (0.102, 0.048, 0.034), (0.0, 0.012, 0.120), (14, 0, 0), dark_mat, 0.008, throt_pivot)
    make_beveled_box("Throttle_Accent_Cap", (0.082, 0.018, 0.012), (0.0, 0.002, 0.139), (14, 0, 0), accent_mat, 0.002, throt_pivot)
    make_beveled_box("Throttle_LED", (0.056, 0.007, 0.006), (0.0, -0.013, 0.122), (14, 0, 0), led_mat, 0.001, throt_pivot)

    # 4. Flanking Native TF2 Holo Auxiliary Monitors (mounted proud of TF2 console knobs — zero clipping)
    for side, holo_mat in ((-1, holo_left_mat), (1, holo_right_mat)):
        sx = side * 0.445
        sy = 0.665
        sz = -0.298
        yaw_in = side * 24.0
        pod = bpy.data.objects.new(f"Side_Holo_Pod_{'L' if side < 0 else 'R'}", None)
        pod.location = Vector((sx, sy, sz))
        pod.rotation_euler = Euler((math.radians(18.0), 0.0, math.radians(yaw_in)), "XYZ")
        bpy.context.scene.collection.objects.link(pod)
        pod.parent = root

        make_beveled_box(f"Side_Pod_Frame_{side}", (0.165, 0.024, 0.108), (0.0, 0.008, 0.0), (0, 0, 0), dark_mat, 0.005, pod)
        make_beveled_box(f"Side_Pod_Trim_{side}", (0.172, 0.014, 0.012), (0.0, -0.004, 0.056), (0, 0, 0), accent_mat, 0.002, pod)
        pm = bpy.data.meshes.new(f"Side_Holo_Screen_{side}")
        bm = bmesh.new()
        w, h = 0.072, 0.044
        v0 = bm.verts.new((-w, -0.005, -h))
        v1 = bm.verts.new((w, -0.005, -h))
        v2 = bm.verts.new((w, -0.005, h))
        v3 = bm.verts.new((-w, -0.005, h))
        fc = bm.faces.new((v0, v1, v2, v3))
        uv_l = bm.loops.layers.uv.new("UVMap")
        for lp, uv in zip(fc.loops, [(0, 0), (1, 0), (1, 1), (0, 1)]):
            lp[uv_l].uv = uv
        bm.normal_update()
        bm.to_mesh(pm)
        bm.free()
        sp = bpy.data.objects.new(f"Side_Holo_Screen_{'L' if side < 0 else 'R'}", pm)
        sp.data.materials.append(holo_mat)
        bpy.context.scene.collection.objects.link(sp)
        sp.parent = pod

    # 5. Diegetic Status LEDs Group (`Status_LEDs` — securely mounted, zero floating bars)
    leds = bpy.data.objects.new("Status_LEDs", None)
    bpy.context.scene.collection.objects.link(leds)
    leds.parent = root
    make_beveled_box("Status_Bar_RadarTop", (0.18, 0.009, 0.008), (0.0, radar_y - 0.040, radar_z + 0.114), (16, 0, 0), led_mat, 0.001, leds)
    if variant == "imc_heavy":
        for side in (-1, 1):
            make_beveled_box(
                f"Status_Bar_Pillar_{'L' if side < 0 else 'R'}",
                (0.011, 0.014, 0.24),
                (side * 0.715, 0.775, 0.02),
                (0, side * 11.0, side * 22.0),
                led_mat,
                0.002,
                leds,
            )
    else:
        # Vanguard: integrated into sleek upper-corner console bevels
        for side in (-1, 1):
            make_beveled_box(
                f"Status_Bar_Console_{'L' if side < 0 else 'R'}",
                (0.11, 0.010, 0.008),
                (side * 0.44, 0.695, -0.242),
                (18.0, 0.0, side * 24.0),
                led_mat,
                0.001,
                leds,
            )


def add_vanguard_panoramic_canopy(
    root: bpy.types.Object,
    armor_mat: bpy.types.Material,
    dark_mat: bpy.types.Material,
    accent_mat: bpy.types.Material,
) -> None:
    """BT-7274 Vanguard Militia panoramic recon frame: slim swept corner A-pillars, compact
    overhead sensor housing with signature orange Militia stripes, keeping ~76% center view open.
    """
    frame = bpy.data.objects.new("Vanguard_Canopy", None)
    bpy.context.scene.collection.objects.link(frame)
    frame.parent = root

    # Compact top center visor housing + slim arched brow strictly in top 7% of viewport
    make_beveled_box("Vanguard_Top_Arch", (1.38, 0.12, 0.052), (0.0, 0.88, 0.470), (-16.0, 0, 0), armor_mat, 0.009, frame)
    make_beveled_box("Vanguard_Top_Optic", (0.28, 0.11, 0.044), (0.0, 0.83, 0.442), (-18.0, 0, 0), dark_mat, 0.007, frame)
    make_beveled_box("Vanguard_Top_Stripe", (0.18, 0.018, 0.010), (0.0, 0.775, 0.432), (-18.0, 0, 0), accent_mat, 0.002, frame)

    # Slim peripheral swept A-pillars (outside central 82% width — frames corners without crowding)
    for side in (-1, 1):
        make_beveled_box(
            f"Vanguard_Slim_Pillar_{side}",
            (0.052, 0.095, 1.02),
            (side * 0.84, 0.83, 0.04),
            (0.0, side * 9.0, side * 20.0),
            armor_mat,
            0.009,
            frame,
        )
        make_beveled_box(
            f"Vanguard_Pillar_Stripe_{side}",
            (0.016, 0.025, 0.16),
            (side * 0.805, 0.79, 0.14),
            (0.0, side * 9.0, side * 20.0),
            accent_mat,
            0.002,
            frame,
        )
        make_beveled_box(
            f"Vanguard_Console_Stripe_{side}",
            (0.16, 0.022, 0.014),
            (side * 0.44, 0.675, -0.370),
            (18.0, 0.0, side * 24.0),
            accent_mat,
            0.002,
            frame,
        )


def add_heavy_imc_armor_canopy(
    root: bpy.types.Object,
    armor_mat: bpy.types.Material,
    dark_mat: bpy.types.Material,
    accent_mat: bpy.types.Material,
) -> None:
    """IMC Heavy Titan reinforced canopy: thicker swept A-pillars, corner armor gussets,
    heavier upper optic brow, designed for maximum Homography edge masking & dramatic metallic highlights.
    """
    canopy = bpy.data.objects.new("IMC_Heavy_Canopy", None)
    bpy.context.scene.collection.objects.link(canopy)
    canopy.parent = root

    for side in (-1, 1):
        make_beveled_box(
            f"IMC_Pillar_Outer_{side}",
            (0.115, 0.165, 1.06),
            (side * 0.795, 0.83, 0.02),
            (0.0, side * 11.0, side * 22.0),
            armor_mat,
            0.016,
            canopy,
        )
        make_beveled_box(
            f"IMC_Pillar_InnerRib_{side}",
            (0.038, 0.085, 0.98),
            (side * 0.728, 0.79, 0.02),
            (0.0, side * 11.0, side * 22.0),
            dark_mat,
            0.007,
            canopy,
        )
        make_beveled_box(
            f"IMC_Corner_Gusset_{side}",
            (0.30, 0.145, 0.088),
            (side * 0.56, 0.82, 0.415),
            (-16.0, side * -18.0, side * 14.0),
            armor_mat,
            0.012,
            canopy,
        )
        make_beveled_box(
            f"IMC_Corner_Accent_{side}",
            (0.16, 0.022, 0.012),
            (side * 0.52, 0.75, 0.388),
            (-16.0, side * -18.0, side * 14.0),
            accent_mat,
            0.002,
            canopy,
        )

    make_beveled_box("IMC_Visor_Brow", (1.44, 0.185, 0.085), (0.0, 0.86, 0.455), (-18.0, 0, 0), armor_mat, 0.014, canopy)
    make_beveled_box("IMC_Optic_Pod_Center", (0.30, 0.145, 0.058), (0.0, 0.80, 0.415), (-22.0, 0, 0), dark_mat, 0.009, canopy)
    make_beveled_box("IMC_Optic_Accent", (0.16, 0.020, 0.012), (0.0, 0.732, 0.398), (-22.0, 0, 0), accent_mat, 0.002, canopy)


def render_preview_pair(variant: str) -> None:
    PREV_DIR.mkdir(parents=True, exist_ok=True)
    cd = bpy.data.cameras.new("PilotCam")
    cd.lens_unit = "FOV"
    cd.angle = math.radians(90.0)
    cd.clip_start = 0.04
    cd.clip_end = 50.0
    cam = bpy.data.objects.new("PilotCam", cd)
    cam.location = Vector((0.0, 0.0, 0.0))
    cam.rotation_euler = Euler((math.radians(90.0), 0.0, 0.0), "XYZ")
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam

    world = bpy.data.worlds.new("PrevWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")

    ld = bpy.data.lights.new("KeyLight", type="AREA")
    ld.size = 1.4
    key_obj = bpy.data.objects.new("KeyLight", ld)
    key_obj.location = Vector((0.45, 1.35, 0.90))
    key_obj.rotation_euler = (Vector((0, 0.65, -0.30)) - key_obj.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(key_obj)

    fd = bpy.data.lights.new("FillLight", type="POINT")
    fd.energy = 16.0
    fd.color = (0.48, 0.80, 1.0)
    fill_obj = bpy.data.objects.new("FillLight", fd)
    fill_obj.location = Vector((0.0, 0.28, 0.14))
    bpy.context.scene.collection.objects.link(fill_obj)

    # Warm dusk preview
    bg.inputs[0].default_value = (0.58, 0.28, 0.15, 1.0)
    bg.inputs[1].default_value = 0.90
    ld.color = (1.0, 0.68, 0.42)
    ld.energy = 190.0
    bpy.context.scene.render.filepath = str(PREV_DIR / f"cockpit_{variant}_dusk.png")
    bpy.ops.render.render(write_still=True)

    # Cool night preview
    bg.inputs[0].default_value = (0.05, 0.12, 0.24, 1.0)
    bg.inputs[1].default_value = 0.70
    ld.color = (0.46, 0.78, 1.0)
    ld.energy = 135.0
    bpy.context.scene.render.filepath = str(PREV_DIR / f"cockpit_{variant}_night.png")
    bpy.ops.render.render(write_still=True)

    for tmp in (cam, key_obj, fill_obj):
        bpy.data.objects.remove(tmp, do_unlink=True)


def build_variant(variant: str) -> dict:
    reset_scene()
    root = bpy.data.objects.new("Cockpit_Root", None)
    bpy.context.scene.collection.objects.link(root)

    if variant == "vanguard":
        # BT-7274 Vanguard Militia smooth olive-green + dark brushed gunmetal + orange accents
        console_mat = make_pbr_material(
            "Vanguard_Console_Metal",
            "metal_plate_02",
            tint_rgb=(0.24, 0.28, 0.26),
            tint_strength=0.62,
            metallic_val=0.72,
            roughness_scale=0.68,
            uv_scale=2.2,
            normal_strength=0.45,
        )
        shell_mat = make_pbr_material(
            "Vanguard_Militia_Armor",
            "green_metal_rust",
            tint_rgb=(0.24, 0.34, 0.22),
            tint_strength=0.58,
            metallic_val=0.58,
            roughness_scale=0.62,
            uv_scale=2.0,
            normal_strength=0.42,
        )
        dark_mat = make_pbr_material(
            "Vanguard_Dark_Trim",
            "metal_plate_02",
            tint_rgb=(0.12, 0.14, 0.16),
            tint_strength=0.78,
            metallic_val=0.76,
            roughness_scale=0.58,
            uv_scale=2.6,
            normal_strength=0.35,
        )
        accent_mat = make_pbr_material(
            "Vanguard_Orange_Accent",
            "metal_plate_02",
            tint_rgb=(0.94, 0.40, 0.08),
            tint_strength=0.88,
            metallic_val=0.42,
            roughness_scale=0.46,
            uv_scale=2.4,
            normal_strength=0.25,
        )
        led_mat = make_emissive_material("Cockpit_Status_LED", (0.14, 0.92, 0.96), strength=2.6)
        holo_l = make_emissive_material("TF2_Holo_Left", (0.20, 0.88, 0.96), strength=1.7, tex_path=VTF_DIR / "holo_map_grid.png")
        holo_r = make_emissive_material("TF2_Holo_Right", (0.98, 0.60, 0.16), strength=1.6, tex_path=VTF_DIR / "military_screen_grid.png")
        eye_src = Vector((0.0, 180.5, 16.5))
        scale = 0.032
        pitch_deg = -4.0
    else:
        # IMC Heavy — Smooth cold-steel blue/navy + brushed titanium + crisp white industrial accents
        console_mat = make_pbr_material(
            "IMC_Console_Titanium",
            "metal_plate_02",
            tint_rgb=(0.26, 0.31, 0.38),
            tint_strength=0.62,
            metallic_val=0.82,
            roughness_scale=0.54,
            uv_scale=2.2,
            normal_strength=0.45,
        )
        shell_mat = make_pbr_material(
            "IMC_Blue_Armor",
            "blue_metal_plate",
            tint_rgb=(0.22, 0.32, 0.46),
            tint_strength=0.60,
            metallic_val=0.78,
            roughness_scale=0.52,
            uv_scale=2.0,
            normal_strength=0.42,
        )
        dark_mat = make_pbr_material(
            "IMC_Carbon_Trim",
            "metal_plate_02",
            tint_rgb=(0.10, 0.12, 0.16),
            tint_strength=0.82,
            metallic_val=0.80,
            roughness_scale=0.50,
            uv_scale=2.8,
            normal_strength=0.35,
        )
        accent_mat = make_pbr_material(
            "IMC_White_Stripe",
            "metal_plate_02",
            tint_rgb=(0.82, 0.88, 0.96),
            tint_strength=0.88,
            metallic_val=0.35,
            roughness_scale=0.42,
            uv_scale=2.4,
            normal_strength=0.20,
        )
        led_mat = make_emissive_material("Cockpit_Status_LED", (0.22, 0.86, 1.0), strength=2.6)
        holo_l = make_emissive_material("TF2_Holo_Left", (0.22, 0.85, 1.0), strength=1.7, tex_path=VTF_DIR / "generic_monitor_02.png")
        holo_r = make_emissive_material("TF2_Holo_Right", (0.28, 0.92, 0.88), strength=1.7, tex_path=VTF_DIR / "holo_map_grid.png")
        eye_src = Vector((0.0, 181.5, 16.0))
        scale = 0.0325
        pitch_deg = -3.0

    import_tf2_cockpit_base(root, console_mat, shell_mat, dark_mat, eye_src, scale, pitch_deg)
    add_movable_controls(root, shell_mat, dark_mat, accent_mat, led_mat, holo_l, holo_r, variant)
    if variant == "imc_heavy":
        add_heavy_imc_armor_canopy(root, shell_mat, dark_mat, accent_mat)
    else:
        add_vanguard_panoramic_canopy(root, shell_mat, dark_mat, accent_mat)

    render_preview_pair(variant)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    glb_path = OUT_DIR / f"titan_cockpit_{variant}.glb"

    total_tris = 0
    for obj in bpy.data.objects:
        if obj.type == "MESH":
            obj.data.calc_loop_triangles()
            total_tris += len(obj.data.loop_triangles)

    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        export_yup=True,
        export_apply=False,
        export_normals=True,
        export_tangents=False,
        export_materials="EXPORT",
        export_image_format="JPEG",
        export_image_quality=80,
        export_draco_mesh_compression_enable=True,
        export_draco_mesh_compression_level=6,
        export_draco_position_quantization=12,
        export_draco_normal_quantization=10,
        export_draco_texcoord_quantization=10,
    )

    size_bytes = glb_path.stat().st_size
    summary = {
        "variant": variant,
        "glb_path": str(glb_path.relative_to(ROOT)),
        "size_mib": round(size_bytes / (1024 * 1024), 3),
        "total_tris": total_tris,
        "objects": len([o for o in bpy.data.objects if o.type == "MESH"]),
    }
    print("[build_tf2_cockpit]", json.dumps(summary))
    return summary


def main() -> None:
    results = []
    for variant in ("vanguard", "imc_heavy"):
        results.append(build_variant(variant))
    print("=== SUMMARY ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
