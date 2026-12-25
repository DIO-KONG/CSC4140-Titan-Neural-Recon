# 3D Cockpit Assets Attribution (`client/public/models/`)

The two authentic *Titanfall 2* first-person Titan cockpit `.glb` models in this directory are built strictly for **non-commercial academic coursework and research (CSC4140 Computer Graphics Final Project)** via our reproducible RPAK/StarPak PBR + Blender 4.2 pipeline ([mdl53_to_obj.py](../../../scripts/assets/mdl53_to_obj.py), [prepare_tf2_pbr_textures.py](../../../scripts/assets/prepare_tf2_pbr_textures.py), [build_tf2_cockpit_glb.py](../../../scripts/assets/build_tf2_cockpit_glb.py)):

1. **`titan_cockpit_vanguard.glb`** — *Authentic BT-7274 / Vanguard-Class Titan Cockpit* (`~1.56 MiB`, `16,093 tris`, Militia olive-titanium PBR + sculpted weathered HOTAS)
2. **`titan_cockpit_imc_heavy.glb`** — *Authentic IMC Cold-Steel Tactical Titan Cockpit* (`~1.57 MiB`, `16,093 tris`, deep gunmetal-navy PBR + tighter combat POV + sculpted weathered HOTAS)

## Upstream Sources & Academic Fair-Use Notice
- **First-Person Titan Cockpit Geometry**: Unmodified Respawn Entertainment *Titanfall 2* `models/weapons/arms/pov_titan_medium_cockpit.mdl` (`ajax_cockpit_console_pov` 10,805 tris + `titan_cockpit` 2,130 tris, preserving original UV islands and iconic 3-panel hexagonal holographic screen seam frame; only the opaque interior projection wall `titan_atlas_int_screen` is hidden to reveal our live neural world stream).
- **Interior PBR Textures**: Extracted from a legally owned retail Steam copy of *Titanfall 2* (`common.rpak` + `common.starpak`) via our local RPAK v7 / StarPak extractor, converting authentic 2K Respawn `ajax_cockpit_console_pov` (`_col`, `_ilm`) and `titan_cockpit` (`_col`, BC5 `_nml`, `_gls`, `_spc`, `_ao`, `_ilm`) maps to glTF 2.0 Metallic-Roughness PBR + screen-masked Sobel micro-relief normals.
- **Sculpted Mechanical HOTAS & Holographic Radar**: Custom camera-local multi-part `Joystick_Pivot` (5-rib rubber bellows boot, twin chrome hydraulic pistons, trigger guard, castle hat), `Throttle_Pivot` (dual-rail quadrant, split twin-grip T-bar, hydraulic damper), frameless circular holographic `Radar_Screen_Mount`, and flush emitter-mounted `Status_LEDs` authored in Blender 4.2 LTS and UV-mapped onto weathered Respawn `titan_cockpit` 2K PBR maps.
- **IP Notice**: All original *Titanfall 2* meshes and textures remain the intellectual property of Respawn Entertainment / Electronic Arts and are used strictly for non-commercial university coursework evaluation.

## Swapping Models
The frontend `CockpitForegroundPass` uses Three.js `GLTFLoader` + offline `DRACOLoader` (`client/public/draco/`) and supports switching models at runtime via `[T]` or `?model=/models/<file>.glb`. Any teammate-authored `.glb` exposing `Console_Base`, `Joystick_Pivot` (or `Joystick`), `Throttle_Pivot`, and `Radar_Screen_Mount` drops in seamlessly.
