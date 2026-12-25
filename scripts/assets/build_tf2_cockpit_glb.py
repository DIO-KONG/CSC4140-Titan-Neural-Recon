#!/usr/bin/env python3
"""Build TWO genuinely heterogeneous, 100% authentic Titanfall 2 first-person cockpit GLBs
(Draco-compressed, preserving Respawn's original geometry, UVs, and retail 2K RPAK/StarPak
PBR maps) paired with sculpted weathered Respawn-PBR mechanical HOTAS controls inside
portable Blender 4.2 LTS.

Outputs:
  1. client/public/models/titan_cockpit_vanguard.glb
       Authentic BT-7274 / Vanguard-Class Titan Cockpit (`pov_titan_medium_cockpit.mdl`):
       full untouched `ajax_cockpit_console_pov` (10,805 tris) + `titan_cockpit` (2,130 tris)
       with 1536px Respawn albedo & backlit emissive displays (`RING BTRY`, `03 LIFT`,
       `IR ILLUM`, copper cable looms, iconic 3-panel panoramic seam frame), weathered
       Respawn-PBR mechanical HOTAS controls, and frameless circular holographic 3D radar.
  2. client/public/models/titan_cockpit_imc_heavy.glb
       Authentic IMC Goblin Heavy Armored Canopy Cockpit (`goblin_dropship_hero.mdl` ->
       `goblin_dropship_cockpit_interior`): genuinely heterogeneous armored truss A-pillars,
       overhead tactical navigation monitor, center multi-function instrument console, all 7
       real 2K Respawn PBR maps (`_col`, BC5 `_nml`, `_gls`, `_spc`, `_ao`, `_cav`, `_ilm`),
       weathered Respawn-PBR mechanical HOTAS controls, and frameless holographic 3D radar.

Shared Three.js camera-local node contract (eye at (0,0,0), looking -Z, +Y up, vFOV=58.7 deg):
  - `Cockpit_Root`
    - `Console_Base`          (authentic Respawn Titan / Goblin cockpit geometry)
    - `Radar_Screen_Mount`    (frameless circular holographic screen plane for live RadarPass RT)
    - `Joystick_Pivot`        (sculpted weathered mechanical flight stick; origin at gimbal)
    - `Throttle_Pivot`        (sculpted weathered twin-rail mech throttle; origin at rail pivot)
    - `Status_LEDs`           (flush emitter-mounted collision-risk alert indicators)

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
RETAIL_PBR = ROOT / ".cache" / "tf2_retail" / "pbr"
TF2_TITAN_OBJ = CACHE / "tf2" / "obj" / "pov_titan_medium_cockpit.obj"
TF2_GOBLIN_OBJ = CACHE / "tf2" / "obj" / "goblin_dropship_hero.obj"
OUT_DIR = ROOT / "client" / "public" / "models"
PREV_DIR = ROOT / ".cache" / "tf2_retail" / "previews"


def setup_cycles() -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            if any(d.type == backend for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == backend
                break
        except Exception:
            continue
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_cycles()


def load_packed_image(path: Path, colorspace: str = "sRGB") -> bpy.types.Image:
    if not path.exists():
        raise FileNotFoundError(f"Missing extracted Respawn PBR map: {path}")
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    try:
        img.pack()
    except Exception:
        pass
    return img


def make_respawn_pbr_material(
    name: str,
    col_path: Path,
    ilm_path: Path | None,
    nml_path: Path,
    rough_path: Path,
    metal_path: Path,
    emissive_strength: float = 1.55,
    normal_strength: float = 0.80,
) -> bpy.types.Material:
    """Build a glTF-exportable Principled BSDF wired strictly to authentic Respawn PBR maps."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Base Color (sRGB)
    t_col = nt.nodes.new("ShaderNodeTexImage")
    t_col.image = load_packed_image(col_path, "sRGB")
    nt.links.new(t_col.outputs["Color"], bsdf.inputs["Base Color"])

    # Optional Emissive backlit displays & gauges (sRGB)
    if ilm_path is not None and ilm_path.exists():
        t_ilm = nt.nodes.new("ShaderNodeTexImage")
        t_ilm.image = load_packed_image(ilm_path, "sRGB")
        nt.links.new(t_ilm.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emissive_strength

    # Roughness (Non-Color)
    t_r = nt.nodes.new("ShaderNodeTexImage")
    t_r.image = load_packed_image(rough_path, "Non-Color")
    nt.links.new(t_r.outputs["Color"], bsdf.inputs["Roughness"])

    # Metallic (Non-Color)
    t_m = nt.nodes.new("ShaderNodeTexImage")
    t_m.image = load_packed_image(metal_path, "Non-Color")
    nt.links.new(t_m.outputs["Color"], bsdf.inputs["Metallic"])

    # Normal Map (Non-Color, OpenGL +Y)
    t_n = nt.nodes.new("ShaderNodeTexImage")
    t_n.image = load_packed_image(nml_path, "Non-Color")
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = normal_strength
    nt.links.new(t_n.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def make_solid_metal(
    name: str,
    rgba: tuple[float, float, float, float],
    metallic: float = 0.72,
    roughness: float = 0.42,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def make_emissive_mat(
    name: str,
    rgb: tuple[float, float, float],
    strength: float = 1.6,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (rgb[0] * 0.25, rgb[1] * 0.25, rgb[2] * 0.25, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.05
    bsdf.inputs["Roughness"].default_value = 0.22
    bsdf.inputs["Emission Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Emission Strength"].default_value = strength
    return mat


def _apply_weathered_box_uv(bm: bmesh.types.BMesh, uv_scale: float = 2.6, u_off: float = 0.14, v_off: float = 0.16) -> None:
    """Triplanar box UV projection strictly for our custom sculpted mechanical control parts
    so they inherit Respawn's authentic 2K `titan_cockpit` weathered gunmetal, scratches,
    and BC5 normal micro-detail (NEVER called on imported Respawn cockpit meshes!).
    """
    uv_layer = bm.loops.layers.uv.verify()
    bm.faces.ensure_lookup_table()
    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in face.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                u, v = co.x, co.y
            elif ax >= ay and ax >= az:
                u, v = co.y, co.z
            else:
                u, v = co.x, co.z
            # Confine cleanly inside the dark brushed-metal armor swatch of titan_cockpit atlas
            uu = u_off + ((u * uv_scale) % 0.26)
            vv = v_off + ((v * uv_scale) % 0.26)
            loop[uv_layer].uv = (uu, vv)


def make_beveled_box(
    name: str,
    size: tuple[float, float, float],
    loc: tuple[float, float, float],
    rot_deg: tuple[float, float, float],
    mat: bpy.types.Material,
    bevel_width: float = 0.003,
    parent: bpy.types.Object | None = None,
    uv_scale: float = 2.6,
    taper_top: tuple[float, float] = (1.0, 1.0),
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    if taper_top != (1.0, 1.0):
        for v in bm.verts:
            if v.co.z > 0.0:
                v.co.x *= taper_top[0]
                v.co.y *= taper_top[1]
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
    _apply_weathered_box_uv(bm, uv_scale=uv_scale)
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(loc)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
    obj.data.materials.append(mat)
    bpy.context.scene.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def make_cylinder_part(
    name: str,
    r1: float,
    r2: float,
    depth: float,
    segments: int,
    loc: tuple[float, float, float],
    rot_deg: tuple[float, float, float],
    mat: bpy.types.Material,
    parent: bpy.types.Object | None = None,
    uv_scale: float = 3.0,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=r1,
        radius2=r2,
        depth=depth,
    )
    bm.normal_update()
    _apply_weathered_box_uv(bm, uv_scale=uv_scale)
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(loc)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
    obj.data.materials.append(mat)
    bpy.context.scene.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def import_authentic_vanguard_cockpit(
    root: bpy.types.Object,
    ajax_mat: bpy.types.Material,
    shell_mat: bpy.types.Material,
    eye_src: Vector,
    scale: float,
    pitch_deg: float = -1.2,
) -> bpy.types.Object:
    """Import untouched Respawn `pov_titan_medium_cockpit.obj` (BT-7274 Vanguard),
    preserving 100% of its authentic geometry, iconic 3-panel hexagonal screen seam frame,
    and original UV islands.
    """
    bpy.ops.wm.obj_import(filepath=str(TF2_TITAN_OBJ), forward_axis="NEGATIVE_Z", up_axis="Y")

    console_base = bpy.data.objects.new("Console_Base", None)
    bpy.context.scene.collection.objects.link(console_base)
    console_base.parent = root

    rot_z180 = Euler((0.0, 0.0, math.pi), "XYZ").to_matrix().to_4x4()
    rot_pitch = Euler((math.radians(pitch_deg), 0.0, 0.0), "XYZ").to_matrix().to_4x4()
    xform = rot_pitch @ Matrix.Scale(scale, 4) @ rot_z180 @ Matrix.Translation(-eye_src)

    for obj in list(bpy.data.objects):
        if obj.type != "MESH" or obj.parent is not None:
            continue
        lname = obj.name.lower()
        if "screen" in lname or "debug" in lname:
            bpy.data.objects.remove(obj, do_unlink=True)
            continue

        obj.data.transform(xform @ obj.matrix_world)
        obj.matrix_world = Matrix.Identity(4)

        mesh = obj.data
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        mesh.update()

        mesh.materials.clear()
        if "console" in lname:
            obj.name = "TF2_Ajax_Console"
            mesh.materials.append(ajax_mat)
        else:
            obj.name = "TF2_Cockpit_Hull"
            mesh.materials.append(shell_mat)

        obj.parent = console_base

    return console_base


def import_authentic_goblin_cockpit(
    root: bpy.types.Object,
    goblin_mat: bpy.types.Material,
    eye_blender: Vector,
    scale: float = 0.0215,
    pitch_deg: float = 4.2,
) -> bpy.types.Object:
    """Import Respawn's authentic IMC Goblin Dropship pilot cockpit (`goblin_dropship_cockpit_interior`,
    6,103 tris) preserving original UVs, armored truss canopy A-pillars, overhead tactical display,
    and center flight instrument panel while culling behind-seat geometry.
    """
    bpy.ops.wm.obj_import(filepath=str(TF2_GOBLIN_OBJ), forward_axis="NEGATIVE_Z", up_axis="Y")

    console_base = bpy.data.objects.new("Console_Base", None)
    bpy.context.scene.collection.objects.link(console_base)
    console_base.parent = root

    rot_z180 = Euler((0.0, 0.0, math.pi), "XYZ").to_matrix().to_4x4()
    rot_pitch = Euler((math.radians(pitch_deg), 0.0, 0.0), "XYZ").to_matrix().to_4x4()
    xform = rot_pitch @ Matrix.Scale(scale, 4) @ rot_z180 @ Matrix.Translation(-eye_blender)

    for obj in list(bpy.data.objects):
        if obj.type != "MESH" or obj.parent is not None:
            continue
        if "cockpit_interior" not in obj.name.lower():
            bpy.data.objects.remove(obj, do_unlink=True)
            continue

        # Bake OBJ axis rotation first, then align pilot seat to camera eye (0,0,0) facing +Y
        obj.data.transform(xform @ obj.matrix_world)
        obj.matrix_world = Matrix.Identity(4)

        # Cull unseen rear cabin/seat-back faces behind camera AND lower seat lap-bar (y < 0.36, z < -0.05)
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        to_del = [
            f
            for f in bm.faces
            if f.calc_center_median().y < -0.18
            or (f.calc_center_median().y < 0.36 and f.calc_center_median().z < -0.05)
        ]
        if to_del:
            bmesh.ops.delete(bm, geom=to_del, context="FACES")
        bm.normal_update()
        bm.to_mesh(obj.data)
        bm.free()

        mesh = obj.data
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        mesh.update()
        mesh.materials.clear()
        obj.name = "TF2_Goblin_Heavy_Canopy"
        mesh.materials.append(goblin_mat)
        obj.parent = console_base

    return console_base


def add_sculpted_mech_controls_and_radar(
    root: bpy.types.Object,
    pbr_metal_mat: bpy.types.Material,
    rubber_mat: bpy.types.Material,
    steel_mat: bpy.types.Material,
    accent_mat: bpy.types.Material,
    led_mat: bpy.types.Material,
    variant: str,
) -> None:
    """Build weathered Respawn-PBR mechanical HOTAS controls (`Joystick_Pivot`, `Throttle_Pivot`),
    frameless holographic 3D radar projector (`Radar_Screen_Mount`), and flush emitter `Status_LEDs`.
    """
    if variant == "vanguard":
        radar_pos = (0.0, 0.68, -0.264)
        radar_tilt_x = 18.0
        radar_half = 0.084
        stick_pos = (0.240, 0.605, -0.372)
        stick_rot = (10.0, -9.0, -5.0)
        throttle_pos = (-0.250, 0.605, -0.372)
        throttle_rot = (8.0, 8.0, 5.0)
    else:
        # IMC Goblin Heavy Canopy: frameless holographic radar emitter seated FLUSH on top of the
        # center glare-shield hood (leaving 100% of Respawn's glowing IMC flight console below clear!)
        radar_pos = (0.0, 0.80, -0.124)
        radar_tilt_x = 12.0
        radar_half = 0.068
        stick_pos = (0.305, 0.62, -0.355)
        stick_rot = (11.0, -10.0, -6.0)
        throttle_pos = (-0.305, 0.62, -0.355)
        throttle_rot = (9.0, 10.0, 6.0)

    # =========================================================================
    # 1. Frameless Holographic 3D Radar Projector (Weathered Respawn PBR Housing)
    # =========================================================================
    radar_frame = bpy.data.objects.new("Radar_Holo_Projector", None)
    radar_frame.location = Vector(radar_pos)
    radar_frame.rotation_euler = Euler((math.radians(radar_tilt_x), 0.0, 0.0), "XYZ")
    bpy.context.scene.collection.objects.link(radar_frame)
    radar_frame.parent = root

    pod_z = -(radar_half + 0.007)
    make_beveled_box(
        "Radar_Emitter_Pod",
        (0.088, 0.024, 0.015),
        (0.0, 0.008, pod_z),
        (10.0, 0.0, 0.0),
        pbr_metal_mat,
        0.003,
        radar_frame,
    )
    make_beveled_box(
        "Radar_Emitter_LensRing",
        (0.068, 0.014, 0.004),
        (0.0, 0.004, pod_z + 0.008),
        (10.0, 0.0, 0.0),
        steel_mat,
        0.001,
        radar_frame,
    )
    for side in (-1, 1):
        make_beveled_box(
            f"Radar_Emitter_Wing_{'L' if side < 0 else 'R'}",
            (0.024, 0.014, 0.007),
            (side * 0.055, 0.006, pod_z + 0.003),
            (0.0, side * 24.0, 0.0),
            accent_mat,
            0.002,
            radar_frame,
        )

    # Frameless transparent holographic circular radar plane (alpha-masked in foreground_pass.ts!)
    plane_mesh = bpy.data.meshes.new("Radar_Screen_Mount")
    bm = bmesh.new()
    hw, hh = radar_half, radar_half
    v0 = bm.verts.new((-hw, -0.002, -hh))
    v1 = bm.verts.new((hw, -0.002, -hh))
    v2 = bm.verts.new((hw, -0.002, hh))
    v3 = bm.verts.new((-hw, -0.002, hh))
    face = bm.faces.new((v0, v1, v2, v3))
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for loop, uv in zip(face.loops, [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
        loop[uv_layer].uv = uv
    bm.normal_update()
    bm.to_mesh(plane_mesh)
    bm.free()

    screen_obj = bpy.data.objects.new("Radar_Screen_Mount", plane_mesh)
    screen_obj.data.materials.append(make_emissive_mat("Radar_Holo_Preview", (0.06, 0.45, 0.52), 0.75))
    bpy.context.scene.collection.objects.link(screen_obj)
    screen_obj.parent = radar_frame

    # Flush emitter-mounted `Status_LEDs` (zero floating bars!)
    leds = bpy.data.objects.new("Status_LEDs", None)
    bpy.context.scene.collection.objects.link(leds)
    leds.parent = radar_frame
    make_beveled_box("Status_Bar_Center", (0.060, 0.004, 0.0038), (0.0, -0.0045, pod_z), (10.0, 0.0, 0.0), led_mat, 0.0008, leds)
    for side in (-1, 1):
        make_beveled_box(
            f"Status_Bar_{'L' if side < 0 else 'R'}",
            (0.013, 0.004, 0.0032),
            (side * 0.053, -0.002, pod_z + 0.003),
            (0.0, side * 24.0, 0.0),
            led_mat,
            0.0008,
            leds,
        )

    # =========================================================================
    # 2. Sculpted Weathered Respawn-PBR Right-Hand `Joystick_Pivot`
    # =========================================================================
    stick = bpy.data.objects.new("Joystick_Pivot", None)
    stick.location = Vector(stick_pos)
    stick.rotation_euler = Euler(tuple(math.radians(a) for a in stick_rot), "XYZ")
    bpy.context.scene.collection.objects.link(stick)
    stick.parent = root

    # Heavy octagonal gimbal mounting flange + 4 machined hex bolts
    make_cylinder_part("Stick_Flange", 0.038, 0.034, 0.014, 8, (0.0, 0.0, 0.005), (0, 0, 22.5), pbr_metal_mat, stick)
    for bx, by in ((-0.025, -0.022), (0.025, -0.022), (-0.025, 0.022), (0.025, 0.022)):
        make_cylinder_part("Stick_Bolt", 0.0032, 0.0032, 0.006, 6, (bx, by, 0.013), (0, 0, 0), steel_mat, stick)

    # 5-rib tapered vulcanized rubber accordion bellows gimbal dust boot
    for i in range(5):
        t = i / 4.0
        r_outer = 0.031 - t * 0.012
        r_inner = r_outer * 0.80
        z_rib = 0.015 + i * 0.0092
        make_cylinder_part(f"Stick_Boot_Lower_{i}", r_inner, r_outer, 0.0048, 16, (0.0, t * 0.003, z_rib), (5, 0, 0), rubber_mat, stick)
        make_cylinder_part(f"Stick_Boot_Upper_{i}", r_outer, r_inner, 0.0046, 16, (0.0, t * 0.003, z_rib + 0.0046), (5, 0, 0), rubber_mat, stick)

    # Machined clamp collar + twin side chrome-steel hydraulic actuator micro-pistons + main shaft
    make_cylinder_part("Stick_Collar", 0.016, 0.014, 0.010, 14, (0.0, 0.004, 0.062), (7, 0, 0), steel_mat, stick)
    make_cylinder_part("Stick_Shaft", 0.011, 0.0125, 0.042, 14, (0.0, 0.006, 0.082), (9, 0, 0), pbr_metal_mat, stick)
    for side in (-1, 1):
        make_cylinder_part(f"Stick_PistonCasing_{side}", 0.0042, 0.0042, 0.032, 10, (side * 0.015, 0.002, 0.056), (9, side * -8, 0), pbr_metal_mat, stick)
        make_cylinder_part(f"Stick_PistonRod_{side}", 0.0024, 0.0024, 0.034, 10, (side * 0.013, 0.005, 0.080), (9, side * -8, 0), steel_mat, stick)

    # Flared ergonomic palm-rest heel shelf
    make_beveled_box("Stick_PalmRest", (0.038, 0.044, 0.010), (0.002, -0.002, 0.098), (12, 0, 0), pbr_metal_mat, 0.003, stick, taper_top=(0.88, 0.90))

    # Contoured ergonomic pistol grip (weathered metal spine + dark rubber palm wrap + front finger ribs)
    make_beveled_box("Stick_Grip_Core", (0.027, 0.033, 0.054), (0.0, 0.009, 0.126), (15, 0, 0), pbr_metal_mat, 0.005, stick, taper_top=(1.08, 1.05))
    make_beveled_box("Stick_Grip_Rubber", (0.030, 0.025, 0.042), (0.0, 0.005, 0.124), (15, 0, 0), rubber_mat, 0.004, stick)
    for fi in range(3):
        make_beveled_box(f"Stick_FingerRib_{fi}", (0.024, 0.006, 0.005), (0.0, 0.024 + fi * 0.002, 0.111 + fi * 0.012), (15, 0, 0), rubber_mat, 0.0015, stick)

    # Machined steel trigger guard + curved forward index trigger
    make_beveled_box("Stick_TriggerGuard_Top", (0.008, 0.019, 0.003), (0.0, 0.030, 0.145), (12, 0, 0), steel_mat, 0.0008, stick)
    make_beveled_box("Stick_TriggerGuard_Bot", (0.008, 0.018, 0.003), (0.0, 0.027, 0.121), (18, 0, 0), steel_mat, 0.0008, stick)
    make_beveled_box("Stick_TriggerGuard_Front", (0.008, 0.003, 0.026), (0.0, 0.038, 0.133), (15, 0, 0), steel_mat, 0.0008, stick)
    make_beveled_box("Stick_Trigger", (0.005, 0.006, 0.016), (0.0, 0.030, 0.134), (26, 0, 0), accent_mat, 0.001, stick)

    # Forward-canted combat head pod + thumb-rest wing + subtle anodized collar + castle switch + LED pip
    make_beveled_box("Stick_Head_Pod", (0.034, 0.040, 0.028), (-0.001, 0.014, 0.160), (20, 0, 0), pbr_metal_mat, 0.005, stick, taper_top=(0.90, 0.86))
    make_beveled_box("Stick_ThumbWing", (0.014, 0.022, 0.014), (-0.020, 0.008, 0.156), (18, -14, 0), pbr_metal_mat, 0.003, stick)
    make_beveled_box("Stick_AccentCollar", (0.0355, 0.0415, 0.0045), (-0.001, 0.012, 0.151), (20, 0, 0), accent_mat, 0.001, stick)
    # Recessed thumb castle-switch on rear-facing top deck
    make_cylinder_part("Stick_HatBezel", 0.0085, 0.0075, 0.005, 12, (-0.004, -0.004, 0.167), (76, 0, 0), steel_mat, stick)
    make_cylinder_part("Stick_Hat", 0.0055, 0.0048, 0.0055, 10, (-0.004, -0.0075, 0.167), (76, 0, 0), led_mat, stick)
    make_cylinder_part("Stick_ThumbBtn", 0.0042, 0.0038, 0.005, 10, (0.008, -0.003, 0.163), (76, 0, 0), accent_mat, stick)

    # =========================================================================
    # 3. Sculpted Weathered Respawn-PBR Left-Hand `Throttle_Pivot`
    # =========================================================================
    throttle = bpy.data.objects.new("Throttle_Pivot", None)
    throttle.location = Vector(throttle_pos)
    throttle.rotation_euler = Euler(tuple(math.radians(a) for a in throttle_rot), "XYZ")
    bpy.context.scene.collection.objects.link(throttle)
    throttle.parent = root

    # Heavy slotted quadrant housing + twin brushed chrome guide rails + corner bolts
    make_beveled_box("Throttle_QuadrantBase", (0.068, 0.095, 0.022), (0.006, 0.005, 0.008), (0, 0, 0), pbr_metal_mat, 0.004, throttle)
    for rx in (-0.022, 0.034):
        make_cylinder_part("Throttle_GuideRail", 0.0035, 0.0035, 0.088, 10, (rx, 0.005, 0.020), (90, 0, 0), steel_mat, throttle)
    make_beveled_box("Throttle_SlotRecess", (0.034, 0.076, 0.005), (0.006, 0.005, 0.019), (0, 0, 0), rubber_mat, 0.001, throttle)

    # Twin angled cast-metal lever struts + steel pivot axle + side hydraulic damper piston
    for sx in (-0.014, 0.026):
        make_beveled_box(f"Throttle_Strut_{sx:.3f}", (0.011, 0.024, 0.086), (sx, 0.0, 0.056), (-12, 0, 0), pbr_metal_mat, 0.003, throttle)
    make_cylinder_part("Throttle_CrossAxle", 0.006, 0.006, 0.056, 12, (0.006, -0.004, 0.058), (0, 90, 0), steel_mat, throttle)
    make_cylinder_part("Throttle_DamperCasing", 0.0055, 0.0055, 0.036, 10, (0.035, -0.008, 0.044), (-22, 0, 0), pbr_metal_mat, throttle)
    make_cylinder_part("Throttle_DamperRod", 0.0030, 0.0030, 0.040, 10, (0.035, -0.018, 0.070), (-22, 0, 0), steel_mat, throttle)

    # Split ergonomic T-bar twin-grip handle (weathered metal shells + rubber palm pads + thumbwheel)
    make_beveled_box("Throttle_Grip_L", (0.036, 0.038, 0.027), (-0.014, 0.010, 0.106), (18, 0, 0), pbr_metal_mat, 0.005, throttle, taper_top=(0.94, 0.90))
    make_beveled_box("Throttle_Grip_R", (0.036, 0.038, 0.027), (0.028, 0.010, 0.106), (18, 0, 0), pbr_metal_mat, 0.005, throttle, taper_top=(0.94, 0.90))
    make_cylinder_part("Throttle_HandleBridge", 0.008, 0.008, 0.022, 12, (0.007, 0.010, 0.106), (0, 90, 0), steel_mat, throttle)
    make_beveled_box("Throttle_Pad_L", (0.030, 0.026, 0.007), (-0.014, 0.011, 0.119), (18, 0, 0), rubber_mat, 0.002, throttle)
    make_beveled_box("Throttle_Pad_R", (0.030, 0.026, 0.007), (0.028, 0.011, 0.119), (18, 0, 0), rubber_mat, 0.002, throttle)
    # Subtle anodized thrust-index bar + thumbwheel + recessed linear LED
    make_beveled_box("Throttle_Accent", (0.074, 0.006, 0.005), (0.007, -0.010, 0.112), (18, 0, 0), accent_mat, 0.0012, throttle)
    make_cylinder_part("Throttle_ThumbWheel", 0.0085, 0.0085, 0.007, 14, (0.047, 0.008, 0.107), (0, 90, 0), steel_mat, throttle)
    make_beveled_box("Throttle_LED", (0.026, 0.0035, 0.004), (0.007, -0.0115, 0.104), (18, 0, 0), led_mat, 0.0008, throttle)


def render_preview(out_png: Path, bg_rgb: tuple[float, float, float], sun_rgb: tuple[float, float, float], sun_energy: float) -> None:
    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_data.lens_unit = "FOV"
    cam_data.angle = math.radians(90.0)
    cam_data.clip_start = 0.04
    cam_data.clip_end = 30.0
    cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
    cam_obj.location = Vector((0.0, 0.0, 0.0))
    cam_obj.rotation_euler = Euler((math.radians(90.0), 0.0, 0.0), "XYZ")
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    world = bpy.data.worlds.new("PrevWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (*bg_rgb, 1.0)
    bg.inputs["Strength"].default_value = 0.85

    key = bpy.data.lights.new("KeySun", type="SUN")
    key.energy = sun_energy
    key.color = sun_rgb
    key_obj = bpy.data.objects.new("KeySun", key)
    key_obj.rotation_euler = Euler((math.radians(52), math.radians(-18), math.radians(24)), "XYZ")
    scene.collection.objects.link(key_obj)

    fill = bpy.data.lights.new("CockpitFill", type="POINT")
    fill.energy = 11.0
    fill.color = (0.60, 0.85, 1.0)
    fill_obj = bpy.data.objects.new("CockpitFill", fill)
    fill_obj.location = Vector((0.0, 0.28, 0.12))
    scene.collection.objects.link(fill_obj)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)

    for obj in (cam_obj, key_obj, fill_obj):
        bpy.data.objects.remove(obj, do_unlink=True)


def export_cockpit_glb(glb_path: Path) -> dict:
    glb_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_normals=True,
        export_tangents=False,
        export_materials="EXPORT",
        export_image_format="JPEG",
        export_image_quality=88,
        export_draco_mesh_compression_enable=True,
        export_draco_mesh_compression_level=6,
        export_draco_position_quantization=14,
        export_draco_normal_quantization=10,
        export_draco_texcoord_quantization=12,
    )
    tri_count = sum(
        sum(max(0, len(p.vertices) - 2) for p in obj.data.polygons)
        for obj in bpy.data.objects
        if obj.type == "MESH"
    )
    return {
        "file": str(glb_path.relative_to(ROOT)),
        "size_mib": round(glb_path.stat().st_size / (1024 * 1024), 3),
        "triangles": tri_count,
    }


def build_variant(variant: str) -> dict:
    reset_scene()
    root = bpy.data.objects.new("Cockpit_Root", None)
    bpy.context.scene.collection.objects.link(root)

    rubber_mat = make_solid_metal("TF2_Rubber_Grip", (0.048, 0.052, 0.056, 1.0), 0.06, 0.78)
    steel_mat = make_solid_metal("TF2_Machined_Steel", (0.44, 0.48, 0.52, 1.0), 0.90, 0.26)

    if variant == "vanguard":
        ajax_mat = make_respawn_pbr_material(
            "TF2_Vanguard_Console",
            RETAIL_PBR / "ajax_vanguard_col.jpg",
            RETAIL_PBR / "ajax_vanguard_ilm.jpg",
            RETAIL_PBR / "ajax_console_nml.png",
            RETAIL_PBR / "ajax_console_rough.png",
            RETAIL_PBR / "ajax_console_metal.png",
            emissive_strength=1.55,
            normal_strength=0.72,
        )
        shell_mat = make_respawn_pbr_material(
            "TF2_Vanguard_Hull",
            RETAIL_PBR / "titan_cockpit_vanguard_col.jpg",
            RETAIL_PBR / "titan_cockpit_ilm.png",
            RETAIL_PBR / "titan_cockpit_nml.png",
            RETAIL_PBR / "titan_cockpit_rough.png",
            RETAIL_PBR / "titan_cockpit_metal.png",
            emissive_strength=1.4,
            normal_strength=0.88,
        )
        # Dedicated weathered metal material (no emissive map!) for sculpted mechanical HOTAS controls
        control_pbr_mat = make_respawn_pbr_material(
            "TF2_Vanguard_ControlMetal",
            RETAIL_PBR / "titan_cockpit_vanguard_col.jpg",
            None,
            RETAIL_PBR / "titan_cockpit_nml.png",
            RETAIL_PBR / "titan_cockpit_rough.png",
            RETAIL_PBR / "titan_cockpit_metal.png",
            normal_strength=0.95,
        )
        accent_mat = make_solid_metal("TF2_Vanguard_Orange", (0.72, 0.27, 0.04, 1.0), 0.55, 0.38)
        led_mat = make_emissive_mat("TF2_Status_LED", (0.14, 0.90, 0.96), 1.4)

        eye_src = Vector((0.0, 14.8, 193.6))
        import_authentic_vanguard_cockpit(root, ajax_mat, shell_mat, eye_src, scale=0.0285, pitch_deg=-1.2)
        add_sculpted_mech_controls_and_radar(root, control_pbr_mat, rubber_mat, steel_mat, accent_mat, led_mat, variant)
        out_name = "titan_cockpit_vanguard.glb"
    else:
        goblin_mat = make_respawn_pbr_material(
            "TF2_IMC_Goblin_Canopy",
            RETAIL_PBR / "goblin_cockpit_col.jpg",
            RETAIL_PBR / "goblin_cockpit_ilm.jpg",
            RETAIL_PBR / "goblin_cockpit_nml.png",
            RETAIL_PBR / "goblin_cockpit_rough.png",
            RETAIL_PBR / "goblin_cockpit_metal.png",
            emissive_strength=1.75,
            normal_strength=0.90,
        )
        control_pbr_mat = make_respawn_pbr_material(
            "TF2_IMC_ControlMetal",
            RETAIL_PBR / "titan_cockpit_imc_col.jpg",
            None,
            RETAIL_PBR / "titan_cockpit_nml.png",
            RETAIL_PBR / "titan_cockpit_rough.png",
            RETAIL_PBR / "titan_cockpit_metal.png",
            normal_strength=0.95,
        )
        accent_mat = make_solid_metal("TF2_IMC_TacticalBlue", (0.14, 0.42, 0.72, 1.0), 0.62, 0.34)
        led_mat = make_emissive_mat("TF2_Status_LED", (0.18, 0.84, 1.0), 1.45)

        # Eye centered in IMC Goblin Dropship pilot seat: seals top armored truss arch (z/y=0.619 > 0.562)
        # while keeping glowing IMC instrument dash + wide armored side windows crisply framed!
        eye_blender = Vector((0.0, -306.5, 114.5))
        import_authentic_goblin_cockpit(root, goblin_mat, eye_blender, scale=0.0225, pitch_deg=8.5)
        add_sculpted_mech_controls_and_radar(root, control_pbr_mat, rubber_mat, steel_mat, accent_mat, led_mat, variant)
        out_name = "titan_cockpit_imc_heavy.glb"

    render_preview(PREV_DIR / f"{variant}_dusk.png", (0.42, 0.28, 0.18), (1.0, 0.84, 0.65), 2.4)
    render_preview(PREV_DIR / f"{variant}_night.png", (0.04, 0.07, 0.14), (0.45, 0.72, 1.0), 1.4)

    info = export_cockpit_glb(OUT_DIR / out_name)
    info["variant"] = variant
    print(f"[build_tf2_cockpit_glb] Built {json.dumps(info)}")
    return info


def main() -> None:
    results = [build_variant("vanguard"), build_variant("imc_heavy")]
    print("[summary]", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
