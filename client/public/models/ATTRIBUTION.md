# 3D Cockpit Assets Attribution (`client/public/models/`)

The two genuinely heterogeneous authentic *Titanfall 2* first-person cockpit `.glb` models in this directory are built strictly for **non-commercial academic coursework and research (CSC4140 Computer Graphics Final Project)** via our reproducible RPAK/StarPak PBR + Blender 4.2 pipeline ([mdl53_to_obj.py](../../../scripts/assets/mdl53_to_obj.py), [prepare_tf2_pbr_textures.py](../../../scripts/assets/prepare_tf2_pbr_textures.py), [build_tf2_cockpit_glb.py](../../../scripts/assets/build_tf2_cockpit_glb.py)):

1. **`titan_cockpit_vanguard.glb`** — *Authentic BT-7274 / Vanguard-Class Titan Cockpit* (`1.556 MiB`, `16,093 tris`, Draco-compressed)
2. **`titan_cockpit_imc_heavy.glb`** — *Authentic IMC Goblin Heavy Armored Canopy Cockpit* (`1.791 MiB`, `4,727 tris`, Draco-compressed)

## Upstream Sources & Academic Fair-Use Notice
- **Vanguard Titan Geometry & Textures**: Unmodified Respawn Entertainment *Titanfall 2* `models/weapons/arms/pov_titan_medium_cockpit.mdl` (`ajax_cockpit_console_pov` 10,805 tris + `titan_cockpit` 2,130 tris, preserving original UV islands and iconic 3-panel hexagonal holographic screen seam frame; only the opaque interior projection wall `titan_atlas_int_screen` is hidden to reveal our live neural world stream), paired with authentic 2K PBR maps extracted from legally owned retail `common.rpak` + `common.starpak` (`ajax_cockpit_console_pov_{col,ilm}` + `titan_cockpit_{col,nml,gls,spc,ao,ilm}`).
- **IMC Goblin Heavy Canopy Geometry & Textures**: Genuine heterogeneous pilot cockpit extracted from Respawn *Titanfall 2* `models/vehicle/goblin_dropship/goblin_dropship_hero.mdl` (`goblin_dropship_cockpit_interior`, armored truss canopy A-pillars + overhead navigation monitor + multi-panel flight instrument console) paired with all 7 real 2K retail PBR maps (`goblin_dropship_cockpit_interior_{col,nml,gls,spc,ao,cav,ilm}`).
- **Sculpted Mechanical HOTAS & Holographic Radar**: Custom camera-local multi-part `Joystick_Pivot` (5-rib rubber bellows boot, twin hydraulic pistons, trigger guard, castle hat), `Throttle_Pivot` (dual-rail quadrant, twin-grip T-bar, hydraulic damper), frameless holographic `Radar_Screen_Mount`, and emitter-mounted `Status_LEDs` authored in Blender 4.2 LTS and textured with weathered Respawn `titan_cockpit` 2K PBR maps (project coursework code).
- **IP Notice**: All original *Titanfall 2* meshes and textures remain the intellectual property of Respawn Entertainment / Electronic Arts and are used strictly for non-commercial university coursework evaluation.

## Swapping Models
The frontend `CockpitForegroundPass` uses Three.js `GLTFLoader` + offline `DRACOLoader` (`client/public/draco/`) and supports switching models at runtime via `[T]` or `?model=/models/<file>.glb`. Any teammate-authored `.glb` exposing `Console_Base`, `Joystick_Pivot` (or `Joystick`), `Throttle_Pivot`, and `Radar_Screen_Mount` drops in seamlessly.
