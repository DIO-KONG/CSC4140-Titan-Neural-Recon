# Team Contribution Statement (`CONTRIBUTION.md`)

**Course**: CSC4140 Computer Graphics — Final Project (*Titan Neural Recon*)  
**Repository**: `https://github.com/DIO-KONG/CSC4140-Titan-Neural-Recon`  
**Audit Snapshot**: `main` branch (`5bac977`) as of `2026-12-28`, verified via `git log`, `git blame`, all local/remote feature branches (`feat/*`), and the complete GitHub Pull Request history (`#1`–`#7`, including merged, closed, and open/superseded PRs).

---

## 1. Team Roster & Quantitative Code Contributions

### 1.1 Merged Ownership on `main`

Every metric below is directly reproducible from Git history on `main` (excluding auto-generated `package-lock.json`, machine-generated `logs/` and `benchmarks/` data, and binary assets) and `git blame` across all tracked core source files (`server/`, `client/src/`, `client/index.html`, `scripts/`, `tests/`, `docs/protocol.md`, `docs/report/main.tex`):

| Member | Chinese Name | Student ID | GitHub / Git Identity | Assigned Role | Commits on `main` | Authored Added / Deleted Lines on `main` (code & docs) | Surviving Core Source (`git blame` on `main`) | PRs Submitted (Merged / Valid / Total) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Wenhao Huang** | 黄文灏 | `124090224` | `@DIO-KONG` (`wenhaohuang`) | Member A (Systems, Cloud Engine & 3D Recon) — **effectively carried full stack** | **54 / 55 (98.2%)** | **+27,175 / -3,671** | **20,638 / 20,781 (99.31%)** | Direct `main` & 3 merged `feat/*` branches |
| **Anran Liang** | 梁安然 | `124090340` | `@Richard-L-AR` (`an ran`) | Member B (60 FPS WebGL2 Frontend) | **1 / 55 (1.8%)** | **+306 / -100** | **143 / 20,781 (0.69%)** | 3 PRs (`#1`, `#3`, `#5`; **1 merged**, 2 closed) |
| **Yaonan Feng** | 冯耀南 | `124090115` | `@Evillersion` | Member C (Gameplay, Assets & Report) | **0 / 55 (0.0%)** | **+0 / -0** | **0 / 20,781 (0.00%)** | 3 valid PRs (`#2`, `#4`, `#6`; **0 merged**) + 1 mis-opened (`#7`) |

#### Surviving Line Ownership by Subsystem (`git blame main`)

| Subsystem | Wenhao Huang (`124090224`) | Anran Liang (`124090340`) | Yaonan Feng (`124090115`) |
| :--- | :---: | :---: | :---: |
| `server/` (World Engine, 3D Recon, Game Loop, WS Server) | **4,148 lines (100.0%)** | 0 (0.0%) | 0 (0.0%) |
| `client/` (60 FPS WebGL2/Three.js Shaders, Radar, HUD, Pacer) | **6,024 lines (97.7%)** | 143 (2.3%) | 0 (0.0%) |
| `scripts/` (Mock Server, Validators, Plots, Colab Tooling) | **7,160 lines (100.0%)** | 0 (0.0%) | 0 (0.0%) |
| `tests/` (`67` pytest + `9` Vitest automated checks) | **2,765 lines (100.0%)** | 0 (0.0%) | 0 (0.0%) |
| `docs/` (`protocol.md`, 6-page SIGGRAPH `main.tex`/`main.pdf`) | **541 lines (100.0%)** | 0 (0.0%) | 0 (0.0%) |

---

### 1.2 Inclusive Code-Change Volume Across `main`, Feature Branches & Valid PRs (`#1`–`#6`, Excl. Mis-Opened PR `#7`)

Surviving `git blame` on `main` reflects only final merged lines and omits unmerged prototype iterations. To fairly account for all attempted engineering effort, the tables below aggregate **line-change volume** (`+additions / -deletions`, total churn = `additions + deletions`) across **`main`**, **all merged and unmerged feature branches**, and **all valid Pull Requests (`#1`–`#6`)**, excluding only the accidentally opened stale-branch **PR `#7`**.

> **Apples-to-Apples Filter**: Auto-generated `client/package-lock.json` (`+1,530/-1` on `main`; `+1,308` duplicated in both PR `#1` and PR `#3`) and raw machine-generated `logs/` + `benchmarks/` artifacts (`+4,612/-26`, all by Wenhao) are excluded from the authored-line denominator so neither lockfiles nor raw experiment logs distort relative shares. PR `#5` (`7c686ac`) is counted **once** (not double-counted across `main` and the PR list). Both **Gross** (sum of all valid PRs `#1`–`#6`) and **Deduplicated** (removing iterative re-submissions where PR `#3` revised PR `#1` and PR `#4` carried PR `#2`'s `171` lines verbatim) totals are reported below.

#### Per-Member Inclusive Code-Change Volume

| Member | Included Branches & PRs | Source Code Churn (`.py/.ts/.js/.glsl/.html/.css/.sh/.ipynb`) | Docs & Config Churn (`.md/.tex/.yaml/.json/.toml/.svg/.txt`) | Gross Authored Churn (`main` + `feat/*` + PR `#1`–`#6`) | Gross Share | Deduplicated Authored Churn (Excl. PR `#1`/`#2` Overlap) | Deduplicated Share |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wenhao Huang** (`124090224`) | `main` + 3 merged `feat/*` branches (`54` commits) | `+23,219 / -3,067` (`26,286`, **94.41%**) | `+3,956 / -604` (`4,560`) | **`+27,175 / -3,671` (`30,846`)** | **92.65%** | **`30,846`** | **94.86%** |
| **Anran Liang** (`124090340`) | `Richard-L-AR:member-b` — PR `#1`, `#3`, `#5` (`4` non-merge commits) | `+1,322 / -100` (`1,422`, **5.11%**) | `+274 / -65` (`339`) | **`+1,596 / -165` (`1,761`)**\* | **5.29%** | **`1,156`** (`PR #3+#5`) | **3.56%** |
| **Yaonan Feng** (`124090115`) | `feat/gameplay-level01` (`#2`), `member-c` (`#4`), `feat/treasure-game` (`#6`) (`6` non-merge commits) | `+121 / -13` (`134`, **0.48%**) | `+552 / -0` (`552`) | **`+673 / -13` (`686`)**† | **2.06%** | **`515`** (`PR #4+#6`) | **1.58%** |
| **Team Total** | All valid branches & PRs `#1`–`#6` (excl. PR `#7`) | `27,842` lines (Gross) / `27,429` (Dedup) | `5,451` lines (Gross) / `5,088` (Dedup) | **`33,293` lines** | **100.00%** | **`32,517` lines** | **100.00%** |

- \* For Anran Liang, raw GitHub PR diffs *including* `npm`-generated `client/package-lock.json` (`+1,308` in PR `#1` and `+1,308` in PR `#3`) total `+4,212 / -165` (`4,377` lines).
- † For Yaonan Feng, binary assets do not produce text line diffs; PR `#2` / `#4` additionally submitted two binary assets (`assets/first_frames/level_01_ruins.png` and `docs/yaonan/consol_base.glb`, `52.69 MiB` / `1.63M` tris).
- Note: If raw `logs/` and `benchmarks/` files (`+4,612 / -26`, all by Wenhao) are also included, Wenhao's gross volume becomes `35,484` lines (`93.55%`), Anran's `4.64%`, and Yaonan's `1.81%`.

#### Breakdown by Feature Branch & Pull Request (`#1`–`#6`, Excl. PR `#7`)

| Author | Branch / PR | Status | Non-Merge Commits | Source Code Diff | Docs & Config Diff | Authored Churn (Excl. Lock/Logs) | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Wenhao Huang | `main` (base Phase 0–2 + final submission) | Merged (`main`) | 28 | `+11,787 / -748` | `+2,717 / -439` | **`15,691`** | Core `server/`, 3D recon, protocol, mock server, `client/` rebuild, ablation/ops, final docs (excl. `+4,612/-26` raw logs/benchmarks) |
| Wenhao Huang | `feat/overnight-sprint` (`9dd0d5e`) | Merged (`main`) | 1 | `+110 / -28` | `+1 / -0` | **`139`** | Post-PR `#5` GLSL `smoothstep` UB & circular point-sprite radar fixes |
| Wenhao Huang | `feat/overnight-full-sprint` (`9dd0d5e..9ec9c2c`) | Merged (`main`) | 16 | `+8,668 / -1,809` | `+1,066 / -62` | **`11,605`** | Retail TF2 RPAK/PBR cockpits, 5 Blender Cycles levels, 6 TF2 captures, diegetic visor HUD, SIGGRAPH report |
| Wenhao Huang | `feat/gameplay-radar-beacons` (`9ec9c2c..036dc4e`) | Merged (`main`) | 9 | `+2,654 / -482` | `+172 / -103` | **`3,411`** | Polar free-space 3D beacons, 112° Heading-Up LIDAR fan, `SO(3)` smoothing, WAN latency hardening, final report |
| Anran Liang | `Richard-L-AR:member-b` — [**PR `#1`**](https://github.com/DIO-KONG/CSC4140-Titan-Neural-Recon/pull/1) | Closed | 2 (+1 merge) | `+413 / -0` | `+158 / -34` | **`605`** | Early Vite/Three.js prototype (raw `+1,879/-34` incl. `1,308`-line `package-lock.json`) |
| Anran Liang | `Richard-L-AR:member-b` — [**PR `#3`**](https://github.com/DIO-KONG/CSC4140-Titan-Neural-Recon/pull/3) | Closed / Superseded | 1 | `+603 / -0` | `+116 / -31` | **`750`** | Revised v0.2 frontend prototype superseding PR `#1` (raw `+2,027/-31` incl. `1,308`-line `package-lock.json`) |
| Anran Liang | `Richard-L-AR:member-b` — [**PR `#5`**](https://github.com/DIO-KONG/CSC4140-Titan-Neural-Recon/pull/5) | **Merged** (`7c686ac`) | 1 | `+306 / -100` | `+0 / -0` | **`406`** | Cockpit-embedded `WebGLRenderTarget` radar, stick/chassis lag, circular point shader |
| Yaonan Feng | `Evillersion:feat/gameplay-level01` — [**PR `#2`**](https://github.com/DIO-KONG/CSC4140-Titan-Neural-Recon/pull/2) | Closed | 1 | `+0 / -0` | `+171 / -0` | **`171`** | Gameplay spec draft, `level_01.yaml`, `things.txt` + binary `level_01_ruins.png` |
| Yaonan Feng | `Evillersion:member-c` — [**PR `#4`**](https://github.com/DIO-KONG/CSC4140-Titan-Neural-Recon/pull/4) | Closed | 3 (+3 merges) | `+0 / -0` | `+343 / -0` | **`343`** | Carries PR `#2`'s `171` lines + `+172` new design-doc lines + binary `consol_base.glb` (`52.69 MiB`) |
| Yaonan Feng | `Evillersion:feat/treasure-game` — [**PR `#6`**](https://github.com/DIO-KONG/CSC4140-Titan-Neural-Recon/pull/6) | Open / Superseded | 2 | `+121 / -13` | `+38 / -0` | **`172`** | Proximity edge-glow shader, treasure HUD, mission briefing modal prototype |
| *Yaonan Feng* | *`Evillersion:main` — [PR `#7`](https://github.com/DIO-KONG/CSC4140-Titan-Neural-Recon/pull/7)* | *Excluded (Mis-Opened)* | *1 (+2 merges)* | *—* | *—* | *Excluded* | *Accidentally opened from stale Dec 14 fork `main` containing only PR `#2`'s old commit (`2b3fd79`); omitted from totals* |

> **Verification Commands** (run at repo root):
> ```bash
> git shortlog -sne main
> git log main --no-merges --author="an ran" --stat
> git fetch origin pull/6/head:pr-6 && git diff --shortstat main...pr-6
> ```

---

## 2. Complete Pull Request Ledger (Including Closed & Superseded PRs)

To ensure fair credit for attempted work that did not reach `main`, all seven GitHub Pull Requests submitted by Member B and Member C are cataloged below verbatim from the repository history:

| PR | Date | Author | Status | Diff Size | Summary & Technical Review Outcome |
| :---: | :--- | :--- | :--- | :--- | :--- |
| [**#1**](https://github.com/DIO-KONG/CSC4140-Titan-Neural-Recon/pull/1) | 2026-12-13 | Anran Liang (`@Richard-L-AR`) | Closed (`12-14`) | 3 commits, `+1879/-34`, 17 files | Initial Vite/Three.js client prototype against early mock server. Closed after review due to `protocol.md` v0.2 field mismatches, missing `ImageBitmap.close()` safety, vertex-only quad homography folding, and missing `SE(3)` 4-latent extrapolation. |
| [**#2**](https://github.com/DIO-KONG/CSC4140-Titan-Neural-Recon/pull/2) | 2026-12-13 | Yaonan Feng (`@Evillersion`) | Closed (`12-14`) | 1 commit, `+171/-0`, 4 files | Early gameplay spec draft and initial `level_01` seed asset attempt. Closed because the submitted seed image and spec did not comply with `protocol.md` / `16:9` calibration requirements. |
| [**#3**](https://github.com/DIO-KONG/CSC4140-Titan-Neural-Recon/pull/3) | 2026-12-16 | Anran Liang (`@Richard-L-AR`) | Closed / Superseded (`12-17`) | 1 commit, `+2027/-31`, 11 files | Follow-up prototype aligning parts of `client/` to `protocol.md` v0.2. Closed because `main` had already been modularly rebuilt by Wenhao to resolve TypeScript compile errors (`unused lastAckEventId`), fragment-shader projective homography pitch/fold bugs, post-calibration `pose_c2w` sync, and OpenCV $\to$ OpenGL radar transform $B=\mathrm{diag}(1,-1,-1)$. |
| [**#4**](https://github.com/DIO-KONG/CSC4140-Titan-Neural-Recon/pull/4) | 2026-12-18 | Yaonan Feng (`@Evillersion`) | Closed (`12-19`) | 6 commits, `+343/-0`, 7 files | Submitted a cockpit design note (`02_titan_cockpit_design.md`) and a `52.69 MiB` `.glb` console/stick mesh (`929k` vertices / `1.63M` triangles + `5.7 MiB` uncompressed PNG textures). Closed for violating repository file-size hygiene and real-time WebGL2 triangle budgets; never re-submitted after optimization guidance. |
| [**#5**](https://github.com/DIO-KONG/CSC4140-Titan-Neural-Recon/pull/5) | 2026-12-18 | Anran Liang (`@Richard-L-AR`) | **Merged (`12-19`, `7c686ac`)** | 1 commit, `+306/-100`, 4 files | Embedded the offscreen `WebGLRenderTarget` radar into the cockpit screen (fixing HiDPI `setViewport` clipping), added two-timescale stick vs. chassis lag (`Joystick_Pivot`/`Throttle_Pivot`) and circular point-sprite discard shader, and lowered frame pacer cap to `4` / added mouse decay. *(Wenhao subsequently fixed follow-up bugs on `main`, restored chunk-aware `cap=18` pacing, reworked `SE(3)` control feel, and redesigned the radar into the 112° Heading-Up LIDAR fan.)* |
| [**#6**](https://github.com/DIO-KONG/CSC4140-Titan-Neural-Recon/pull/6) | 2026-12-26 | Yaonan Feng (`@Evillersion`) | Open / Superseded | 2 commits, `+159/-13`, 9 files | Prototyped proximity green screen-edge glow, treasure-hunt HUD text, and a mission briefing modal. Not merged because it zeroed out `treasure_offsets = ()` on all 11 default sectors, inverted radar coordinates in the initial commit, omitted `explored_ratio` prefix & `uFlipRadarY` fixes, and relied on static treasure coordinates that break under neural drift. The high-level UX idea (proximity glow + startup briefing modal) was re-implemented properly by Wenhao using polar free-space 3D Recon Beacons. |
| [**#7**](https://github.com/DIO-KONG/CSC4140-Titan-Neural-Recon/pull/7) | 2026-12-27 | Yaonan Feng (`@Evillersion`) | Open / Invalid | 3 commits, `+171/-0` on stale base | Opened accidentally from an outdated fork `main` branch (`-14,813` lines relative to current `main`) requesting a live G4 test; unmergeable. |

---

## 3. Detailed Per-Member Deliverable Breakdown

### Wenhao Huang (`黄文灏`, `124090224`)
- **Cloud World Engine & Compute Orchestration (`server/`, `scripts/colab/`)**: Deployed `lingbot-world-v2-realtime` (FP8 + SageAttention 2.2 + persistent TorchInductor cache) on Google Colab G4 (RTX PRO 6000, 96 GB), implemented the causal zero-tail VAE fastpath (`38–81 s -> 2.67 s`), deterministic `1.0 s` intro calibration sweep, Lie-algebra $SO(3)$ smoothing + pure relative $SE(3)$ pose extraction (`24°/s`), and Cloudflare Named Tunnel streaming (`17.8×` over SSH relay).
- **Streaming 3D Reconstruction (`server/recon_3d.py`)**: Integrated colocated `LingBot-Map 2.0` and designed the **Option A Bounded-FOV Sliding Window** (`847–862 ms` steady-state, multi-view voxel consensus `hit >= 2`, torso-band collision risk).
- **WAN Transport & Telemetry (`server/ws_server.py`, `client/src/net/ws_client.ts`)**: Authored `docs/protocol.md` (v0.2), offline `scripts/mock_server.py`, priority queues (`map_q > frame_q(20) > game_q`), `compression=None` + `write_limit=1 MiB`, auto-reconnect, and orthogonal `[H]` telemetry (Link RTT 1 Hz WS `ping`/`pong` vs. Stream E2E Ack vs. Frame Gap).
- **60+ FPS WebGL2/Three.js CG Frontend (`client/`)**: Re-architected and finalized the 4-pass CG pipeline — chunk-aware `AsyncFramePacer(16, 18)`, `framePoseC2W`-anchored per-fragment Homography + 5-tap AMD FidelityFX CAS + beacon lock glow, real-time `16×9` background light coupling + PMREM IBL, Heading-Up `368×256` 112° *Titanfall 2* holographic LIDAR fan radar, diegetic *Titanfall 2* visor HUD, mandatory Input OSD, and 11-sector Deployment Modal.
- **3D/2D Assets & Closed-Loop Gameplay (`assets/`, `server/game_loop.py`)**: Unpacked and converted authentic *Titanfall 2* retail RPAK/StarPak PBR cockpits (`BT-7274 Vanguard` & `IMC Cold-Steel Titan` + weathered HOTAS, Draco-compressed), captured 6 calibrated in-game *Titanfall 2* sectors (`hFOV=90°`), rendered 5 Blender 4.2 Cycles RTX metric-depth sectors (`*_depth.npy`), and implemented the polar free-space visibility-horizon 3D Recon Beacon state machine.
- **Verification, Benchmarks, Demo Video & SIGGRAPH Report (`benchmarks/`, `tests/`, `docs/report/`)**: Executed all real G4 benchmarks & 3 controlled A/B ablations, wrote `67` pytest + `9` Vitest + `11` asset validator checks, recorded and verified the live 1.0× gameplay demo video, and authored the 6-page SIGGRAPH report (`docs/report/main.pdf`).

### Anran Liang (`梁安然`, `124090340`)
- Submitted early client prototypes (PRs `#1`, `#3`) and one merged frontend PR (**PR `#5`**, `7c686ac`) contributing cockpit-embedded `WebGLRenderTarget` radar mounting (HiDPI `setViewport` fix), two-timescale joystick/chassis damping, and the circular point-sprite discard shader (`143` surviving lines on `main`, `0.69%` of core source).
- Left personal `AGENTS.md` / `docs/member_b/` profile notes unpopulated (`TODO`) on `main` and did not participate in final live-G4 debugging, LIDAR fan redesign, or report writing.

### Yaonan Feng (`冯耀南`, `124090115`)
- Submitted four PRs (`#2`, `#4`, `#6`, `#7`), none of which could be merged directly due to asset-size/polycount violations (`52.69 MiB` / `1.63M` tris in PR `#4`), regressions/uninitialized configs on default levels (PR `#6`), or stale-branch conflicts (PR `#7`).
- Provided high-level conceptual suggestions (cockpit openness note in PR `#4`; proximity green edge-glow and startup mission-briefing UX concept in PR `#6`), which Wenhao re-implemented properly on `main`.
- Left `AGENTS.md` / `docs/member_c/` unpopulated (`TODO`) on `main` and did not produce usable calibrated assets, demo recordings, or report sections.

---

## 4. AI-Assisted Development Disclosure Note

- **Wenhao Huang (`124090224`)** systematically logged **33 structured table entries** in [`AI_Usage_Log.md`](AI_Usage_Log.md) documenting every major AI-scaffolded module, asset pipeline, benchmark run, and manual bug fix.
- **Anran Liang (`124090340`)** and **Yaonan Feng (`124090115`)** also utilized AI coding assistants when drafting their PRs (`#1`–`#7`), as reflected in PR templates, code style, and commit notes; however, neither teammate contributed merged disclosure rows to `main`'s `AI_Usage_Log.md` (Anran Liang did not add entries in any PR; Yaonan Feng appended a brief 2-line bullet note in unmerged PR `#6`; existing `AI_Usage_Log.md` rows on `main` referencing PR `#5` / PR `#6` were recorded by Wenhao during code review and integration).

---

## 5. Summary for Instructor Evaluation

Based strictly on the verifiable Git commit history, surviving codebase on `main` (`99.31% / 0.69% / 0.00%`), inclusive authored code-change volume across `main`, all `feat/*` branches, and all valid PRs `#1`–`#6` (`92.65% / 5.29% / 2.06%` gross; `94.86% / 3.56% / 1.58%` deduplicated), hardware benchmarking, asset production, live demo recording, and 6-page SIGGRAPH report authorship:
- **Wenhao Huang (`124090224`)**: Primary author & end-to-end implementer of the submitted system, experiments, assets, demo video, and technical report (`99.31%` surviving core source on `main`; `92.65%` gross / `94.86%` deduplicated inclusive authored change volume).
- **Anran Liang (`124090340`)**: Limited frontend prototype contribution (`1` merged PR `#5`, `0.69%` surviving core source on `main`; `5.29%` gross / `3.56%` deduplicated inclusive authored change volume across PRs `#1`, `#3`, `#5`).
- **Yaonan Feng (`124090115`)**: Minor conceptual/unmerged prototype submissions (`0` merged commits on `main`, `0.00%` surviving core source on `main`; `2.06%` gross / `1.58%` deduplicated inclusive authored change volume across valid PRs `#2`, `#4`, `#6`, plus 2 unmerged binary assets).

Final individual credit allocation is respectfully submitted to the course instructor and TA team for review.
