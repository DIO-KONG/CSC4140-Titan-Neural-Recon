# 3D Cockpit Assets Attribution (`client/public/models/`)

The two Titanfall-inspired first-person cockpit `.glb` models in this directory are built strictly for **non-commercial academic coursework and research (CSC4140 Computer Graphics Final Project)** via our reproducible Blender pipeline ([fetch_tf2_cockpit.py](../../../scripts/assets/fetch_tf2_cockpit.py), [mdl53_to_obj.py](../../../scripts/assets/mdl53_to_obj.py), [build_tf2_cockpit_glb.py](../../../scripts/assets/build_tf2_cockpit_glb.py)):

1. **`titan_cockpit_vanguard.glb`** — *BT-7274 Vanguard (Open Panoramic Recon)*
2. **`titan_cockpit_imc_heavy.glb`** — *IMC Heavy (Armored Canopy)*

## Upstream Sources & Licenses
- **Base First-Person Cockpit Console & Frame Geometry**: Extracted from *Titanfall 2* `models/weapons/arms/pov_titan_medium_cockpit.mdl` (Respawn Entertainment / Electronic Arts; publicly mirrored for community modding at `Syampuuh/Titanfall2`) and decompiled with `taskinoz/r2-model-compiler` (`mdl53.py` / `decompile53.py`). Native holo-screen textures decoded from `materials/models/holo_screens/*.vtf`. Used strictly under non-commercial educational/academic research fair-use principles; all IP belongs to Respawn Entertainment / EA.
- **Scanned PBR Metal & Armor Textures**: 100% **CC0 (Public Domain)** textures from [Poly Haven](https://polyhaven.com/) (`metal_plate`, `metal_plate_02`, `blue_metal_plate`, `green_metal_rust`, `metal_grate_rusty`).
- **Movable Rigged Sub-Components**: Custom camera-local `Radar_Screen_Mount`, `Joystick_Pivot`, `Throttle_Pivot`, `Status_LEDs`, and heavy canopy framing authored in Blender 4.2 LTS (MIT / project coursework code).

## Swapping Models
The frontend `CockpitForegroundPass` uses Three.js `GLTFLoader` + offline `DRACOLoader` (`client/public/draco/`) and supports switching models at runtime via the HUD toggle or `?model=/models/<file>.glb` query parameter. Any teammate-authored `.glb` exposing `Console_Base`, `Joystick_Pivot` (or `Joystick`), `Throttle_Pivot`, and `Radar_Screen_Mount` drops in seamlessly.
