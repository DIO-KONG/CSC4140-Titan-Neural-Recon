#!/usr/bin/env python3
"""Rename raw 2560x1440 Titanfall 2 in-game captures in `.cache/tf2_shots_raw/` by scene
content and curate the top 6 distinct Typhon / IMC Frontier sectors into `832x464`
(latent-aligned 16:9, calibrated hFOV=90 deg via `cl_fovScale 1.0534`) PNGs + v0.2 YAMLs
in `assets/first_frames/` and `client/public/levels/`.

Keeps existing Blender Cycles metric-depth sectors (`level_01..05`) intact on disk and
lists the 6 real Titanfall 2 sectors first in `client/public/levels/index.json` followed
by 2 OpenEXR metric-depth calibration sectors for ablation experiments.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / ".cache" / "tf2_shots_raw"
FF_DIR = ROOT / "assets" / "first_frames"
PUB_DIR = ROOT / "client" / "public" / "levels"

# Complete descriptive rename table for all 20 captured 2560x1440 screenshots (10 spots x 2)
RENAME_MAP: list[tuple[str, str]] = [
    ("1237970_20261225100514_1.png", "01a_mp_crashsite3_outpost_pods.png"),
    ("1237970_20261225100516_1.png", "01b_mp_crashsite3_outpost_pods.png"),
    ("1237970_20261225100712_1.png", "02a_mp_crashsite3_waterfall_gorge.png"),
    ("1237970_20261225100715_1.png", "02b_mp_crashsite3_waterfall_gorge.png"),
    ("1237970_20261225101011_1.png", "03a_mp_crashsite3_canyon_ravine.png"),
    ("1237970_20261225101015_1.png", "03b_mp_crashsite3_canyon_ravine.png"),
    ("1237970_20261225101225_1.png", "04a_mp_forwardbase_kodai_reactor_bay.png"),
    ("1237970_20261225101231_1.png", "04b_mp_forwardbase_kodai_reactor_bay.png"),
    ("1237970_20261225101333_1.png", "05a_mp_forwardbase_kodai_control03_ridge.png"),
    ("1237970_20261225101339_1.png", "05b_mp_forwardbase_kodai_control03_ridge.png"),
    ("1237970_20261225101543_1.png", "06a_mp_complex3_ares_atrium.png"),
    ("1237970_20261225101547_1.png", "06b_mp_complex3_ares_atrium.png"),
    ("1237970_20261225101705_1.png", "07a_mp_complex3_artificial_habitat.png"),
    ("1237970_20261225101708_1.png", "07b_mp_complex3_artificial_habitat.png"),
    ("1237970_20261225101853_1.png", "08a_mp_black_water_canal_fog_ravine.png"),
    ("1237970_20261225101856_1.png", "08b_mp_black_water_canal_fog_ravine.png"),
    ("1237970_20261225101924_1.png", "09a_mp_black_water_canal_dam_bridge.png"),
    ("1237970_20261225101927_1.png", "09b_mp_black_water_canal_dam_bridge.png"),
    ("1237970_20261225102316_1.png", "10a_sp_crashsite_mcs_macallan_bt.png"),
    ("1237970_20261225102329_1.png", "10b_sp_crashsite_mcs_macallan_bt.png"),
]

# Top 6 curated S+ sectors covering maximum biome, lighting, architecture & lore diversity
CURATED_SECTORS = [
    {
        "id": "tf2_01_crashsite_outpost",
        "source_raw": "01b_mp_crashsite3_outpost_pods.png",
        "source_map": "mp_crashsite3",
        "title": "Typhon Crash Site — Outpost",
        "subtitle": "TF2 In-Game (hFOV=90°) · Tactical drop pods & alien canyon corridor",
        "prompt": (
            "First-person view moving forward along a rugged alien canyon trail on Planet Typhon, "
            "weathered metallic sci-fi tactical outpost pods with glowing blue beacon lamps flanking "
            "both sides of the dirt path, stratified gray sandstone cliffs and lush green alien trees "
            "ahead under crisp overcast Frontier daylight, realistic Titanfall 2 sci-fi game footage, no HUD."
        ),
        "stage_prompts": [
            "Drifting mist and distant orbital smoke sweep across the Typhon canyon cliffs as Militia uplink lamps pulse brighter.",
            "Golden Frontier sunlight breaks through the high canyon clouds, casting sharp metallic glints across the outpost pods.",
        ],
        "collision_risk_threshold": 0.56,
        "beacon_labels": ["SRS Pod Telemetry", "Canyon Ridge Relay", "Drop-Zone Uplink"],
    },
    {
        "id": "tf2_02_kodai_reactor_bay",
        "source_raw": "04b_mp_forwardbase_kodai_reactor_bay.png",
        "source_map": "mp_forwardbase_kodai",
        "title": "Forwardbase Kodai — Bay 03",
        "subtitle": "TF2 In-Game (hFOV=90°) · Dark-to-bright IMC Titan hangar & fiery floor trench",
        "prompt": (
            "First-person view advancing down a massive shadowed IMC military Titan hangar bay, "
            "heavy white-and-orange industrial steel walls stamped 03, stacked metallic cargo crates "
            "on the left, glowing molten orange exhaust trench down the center floor leading straight "
            "into a brightly sunlit canyon exit archway, realistic sci-fi game lighting, no HUD."
        ),
        "stage_prompts": [
            "Amber reactor warning strobes pulse across Bay 03 steel ribs as warm heat shimmer rises from the floor trench.",
            "Bright desert daylight floods deeper into the IMC hangar bay as blast doors vent faint industrial steam.",
        ],
        "collision_risk_threshold": 0.52,
        "beacon_labels": ["Reactor Trench Node", "Bay 03 Blast Core", "Hangar Exit Beacon"],
    },
    {
        "id": "tf2_03_blackwater_bridge",
        "source_raw": "09a_mp_black_water_canal_dam_bridge.png",
        "source_map": "mp_black_water_canal",
        "title": "Black Water — Dam Approach",
        "subtitle": "TF2 In-Game (hFOV=90°) · Paved IMC fortress bridge & misty alpine cliff dam",
        "prompt": (
            "First-person view advancing straight across a wide weathered IMC concrete security road bridge "
            "with yellow center lane lines, armored industrial gatehouses and utility crates flanking both sides, "
            "leading directly toward a colossal futuristic hydroelectric fortress carved into towering misty "
            "mountain cliffs under cool overcast skies, realistic Titanfall 2 game footage, no HUD."
        ),
        "stage_prompts": [
            "Cool mountain fog drifts lower across the Black Water bridge while fortress floodlights power up along the dam.",
            "Cold Frontier drizzle dampens the asphalt bridge, reflecting crisp steel-blue lights from the hydroelectric fortress.",
        ],
        "collision_risk_threshold": 0.58,
        "beacon_labels": ["Gate T-7 Checkpoint", "Bridge Security Hub", "Hydro Dam Core"],
    },
    {
        "id": "tf2_04_kodai_control_ridge",
        "source_raw": "05b_mp_forwardbase_kodai_control03_ridge.png",
        "source_map": "mp_forwardbase_kodai",
        "title": "Kodai Ridge — Control 03",
        "subtitle": "TF2 In-Game (hFOV=90°) · Sun-drenched amber highlands & cliffside mega-bunker",
        "prompt": (
            "First-person view crossing a sun-drenched golden-amber IMC forwardbase rooftop ridge with "
            "weathered steel blast grates and dry highland scrub, facing a colossal 03 CONTROL concrete "
            "military fortress built directly into towering desert cliffs flanked by massive white industrial "
            "silos, warm dusty sunlit haze, realistic sci-fi game footage, no HUD."
        ),
        "stage_prompts": [
            "Warm ochre dust clouds blow across the Kodai rooftop grates as golden afternoon sunlight intensifies on Control 03.",
            "Late-day Frontier sunset shifts the desert cliffs into deep copper and amber hues across the IMC silos.",
        ],
        "collision_risk_threshold": 0.58,
        "beacon_labels": ["Roof Array Alpha", "Silo Perimeter Node", "Control 03 Gate"],
    },
    {
        "id": "tf2_05_ares_complex_atrium",
        "source_raw": "06b_mp_complex3_ares_atrium.png",
        "source_map": "mp_complex3",
        "title": "ARES Division — Fold Complex",
        "subtitle": "TF2 In-Game (hFOV=90°) · Sleek corporate sci-fi courtyard & Fold Ring sky",
        "prompt": (
            "First-person view moving through a sleek futuristic IMC ARES Division corporate research courtyard, "
            "clean white and crimson architectural concrete colonnades, glass storefronts, ornamental trees "
            "and shaded paved promenade curving forward beneath a giant white sci-fi dome ring against a misty "
            "sky, crisp realistic Titanfall 2 sci-fi lighting, no HUD."
        ),
        "stage_prompts": [
            "Subtle cyan laboratory illumination glows along the ARES Division colonnades beneath the towering Fold Complex dome.",
            "Cool twilight settles over the ARES courtyard, highlighting crisp white and crimson architectural beacons.",
        ],
        "collision_risk_threshold": 0.54,
        "beacon_labels": ["ARES Lobby Terminal", "Courtyard Security Node", "Fold Dome Uplink"],
    },
    {
        "id": "tf2_06_macallan_crashsite",
        "source_raw": "10a_sp_crashsite_mcs_macallan_bt.png",
        "source_map": "sp_crashsite",
        "title": "Typhon — MCS James Macallan",
        "subtitle": "TF2 Campaign (hFOV=90°) · Lush alien jungle ruins & crashed Militia carrier",
        "prompt": (
            "First-person view advancing through a dramatic sunlit alien jungle canyon on Planet Typhon, "
            "mossy boulders, tropical palms and stone ruin slabs flanking a misty clearing with a weathered "
            "green Vanguard Titan standing near the rocky overlook and the colossal crashed hull of the "
            "MCS James Macallan starship looming through volumetric sunbeams, realistic Titanfall 2 footage, no HUD."
        ),
        "stage_prompts": [
            "Volumetric shafts of Typhon sunlight pierce through the jungle canopy as faint mist swirls below the crashed carrier.",
            "Distant emergency beacons flicker across the hull of the MCS James Macallan over the lush alien canyon.",
        ],
        "collision_risk_threshold": 0.55,
        "beacon_labels": ["SRS Drop Beacon", "Macallan Black-Box", "Vanguard Link Point"],
    },
]

# Keep 2 calibrated Blender Cycles OpenEXR metric-depth sectors in the modal as ablation references
METRIC_DEPTH_REFS = ("level_01_dusk_ruins", "level_02_industrial_corridor")


def write_yaml(sec: dict) -> None:
    sid = sec["id"]
    beacons_yaml = "\n".join(f'    - "{b}"' for b in sec["beacon_labels"])
    stages_yaml = "\n".join(f'  - "{s}"' for s in sec["stage_prompts"])
    text = f"""# {sid}.yaml — {sec['title']}
# Real in-game Titanfall 2 capture ({sec['source_map']}, 2560x1440 -> 832x464 Lanczos, cl_fovScale=1.0534 -> hFOV=90 deg, no HUD)
# Protocol alignment: docs/protocol.md v0.2 (uses 1.0s Intro Calibration Sweep for auto metric scale)

session_id: {sid}
title: "{sec['title']}"
subtitle: "{sec['subtitle']}"
size: "832x464"
fps: 16
num_frames: 16
num_inference_steps: 4
guidance_scale: 1.0
enable_3d_map: true

first_frame: assets/first_frames/{sid}.png
client_preview: "/levels/{sid}.png"

camera_intrinsics:
  width: 832
  height: 464
  hfov_deg: 90.0
  vfov_deg: 58.7
  cam_height_m: 2.4
  roll_deg: 0.0
  pitch_deg: 0.0
  source_engine: "Titanfall 2 (Source Hor+, cl_fovScale=1.0534, 2560x1440)"

prompt: >-
  {sec['prompt']}

stage_prompts:
{stages_yaml}

gameplay:
  hp_max: 100
  time_limit_s: 180
  collision_risk_threshold: {sec['collision_risk_threshold']}
  damage_per_hit: 12
  damage_cooldown_s: 1.2
  artifacts_total: 3
  scan_cooldown_s: 3.0
  exploration_thresholds: [0.18, 0.36, 0.55]
  beacon_labels:
{beacons_yaml}
"""
    (FF_DIR / f"{sid}.yaml").write_text(text, encoding="utf-8")


def main() -> None:
    # 1. Rename all 20 raw captures cleanly in `.cache/tf2_shots_raw/`
    for old_name, new_name in RENAME_MAP:
        old_p = RAW_DIR / old_name
        new_p = RAW_DIR / new_name
        if old_p.exists() and not new_p.exists():
            old_p.rename(new_p)
            print(f"[rename] {old_name} -> {new_name}")

    # 2. Downscale the 6 curated winners to exact 832x464 PNG + generate YAMLs
    catalog: list[dict] = []
    for sec in CURATED_SECTORS:
        src = RAW_DIR / sec["source_raw"]
        if not src.exists():
            raise FileNotFoundError(f"Missing curated raw screenshot: {src}")
        im = Image.open(src).convert("RGB").resize((832, 464), Image.Resampling.LANCZOS)
        dst_ff = FF_DIR / f"{sec['id']}.png"
        dst_pub = PUB_DIR / f"{sec['id']}.png"
        im.save(dst_ff, optimize=True)
        shutil.copy2(dst_ff, dst_pub)
        write_yaml(sec)
        catalog.append(
            {
                "id": sec["id"],
                "title": sec["title"],
                "subtitle": sec["subtitle"],
                "preview": f"/levels/{sec['id']}.png",
                "prompt": sec["prompt"],
            }
        )
        print(f"[curate] {sec['id']:28s} <- {sec['source_raw']} ({dst_ff.stat().st_size/1024:.1f} KB)")

    # 3. Append the 2 calibrated Blender Cycles OpenEXR metric-depth ablation references
    old_index = json.loads((PUB_DIR / "index.json").read_text(encoding="utf-8"))
    old_by_id = {entry["id"]: entry for entry in old_index}
    for ref_id in METRIC_DEPTH_REFS:
        if ref_id in old_by_id:
            entry = dict(old_by_id[ref_id])
            if "[Metric Depth]" not in entry["subtitle"]:
                entry["subtitle"] = f"[Blender OpenEXR Depth Ref] {entry['subtitle']}"
            catalog.append(entry)

    (PUB_DIR / "index.json").write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[catalog] Wrote {len(catalog)} sectors to {PUB_DIR / 'index.json'}")


if __name__ == "__main__":
    main()
