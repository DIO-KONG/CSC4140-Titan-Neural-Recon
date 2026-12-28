# Titan Neural Recon — CSC4140 Real-Time Interactive Generative Game

A playable, closed-loop real-time interactive generative game powered by **`robbyant/lingbot-world-v2-1.3b-causal-fast`** and **`LingBot-Map 2.0`**, combining an **18–20 FPS cloud neural world engine** (`832×464`, Hybrid Pathway A+B) and **bounded-FOV streaming 3D reconstruction** with a **60+ FPS local WebGL2 + Three.js hybrid CG frontend** decoupled via [`docs/protocol.md`](docs/protocol.md) (v0.2).

- **Source Repository**: `https://github.com/DIO-KONG/CSC4140-Titan-Neural-Recon` (`git clone https://github.com/DIO-KONG/CSC4140-Titan-Neural-Recon.git`)
- **Technical Report (6-page SIGGRAPH PDF)**: [`docs/report/main.pdf`](docs/report/main.pdf) ([LaTeX source](docs/report/main.tex))
- **Team Contribution Statement**: [`CONTRIBUTION.md`](CONTRIBUTION.md)
- **Mandatory AI Disclosure Log**: [`AI_Usage_Log.md`](AI_Usage_Log.md)
- **Measured Hardware Benchmarks & Ablations**: [`benchmarks/`](benchmarks/README.md)

---

## Key Features & Architecture

- **Cloud Inference & 3D Perception (`server/`, Google Colab G4 — RTX PRO 6000 96 GB)**:
  - `kaarelkaarelson/lingbot-world-v2-realtime` (`sm_120`, FP8 DiT + SageAttention 2.2 + FP16 Chunked VAE + zero-tail causal VAE fastpath, measured `18.19–20.38 FPS` at `832×464`), deterministic `1.0 s` intro calibration sweep, Lie-algebra $SO(3)$ smoothing + relative $SE(3)$ pose deltas (`24°/s`), and `<1 s` hot reset.
  - Co-located **`LingBot-Map 2.0` Option A Bounded-FOV 3D Reconstruction** (`512×288`, `847–862 ms` steady-state updates, multi-view voxel consensus `hit >= 2`, torso-band collision risk).
  - Config-driven **`GameLoopManager`** (`server/game_loop.py`) with polar free-space visibility-horizon 3D Recon Beacons ($d_{\text{cand}} \le 0.68\,R_{\text{free}}(\theta)$), soft-collision Titan shield damage, dynamic `stage_prompts` world evolution, and Mission Complete / Hull Failure closure.
  - WAN-hardened WebSocket + MessagePack server (`server/ws_server.py`: priority queues `map_q > frame_q(20) > game_q`, `compression=None`, `write_limit=1 MiB`, `1 Hz` WS `ping`/`pong` Link RTT telemetry) over **Cloudflare Named Tunnel** (`wss://colab.diokong.com/v1/realtime_video/generate`).

- **Local 60+ FPS Hybrid CG Frontend (`client/`, WebGL2 + Three.js + Vite + TypeScript)**:
  - **Chunk-Aware 16-Frame Adaptive Pacer** (`AsyncFramePacer(16, 18)`) with epoch-safe `createImageBitmap` decoding and auto-reconnect.
  - **Pass 0 (3D LIDAR Radar)**: OpenCV $\to$ OpenGL transform $B = \mathrm{diag}(1,-1,-1)$, Heading-Up `368×256` offscreen render target projected onto a frameless **112° *Titanfall 2* holographic LIDAR fan shader** with live 3D beacons and sonar pulse waves.
  - **Pass 1 (Neural BG + Post-FX)**: Per-fragment rotational Homography ($H = K\Delta R K^{-1}$, anchored to `framePoseC2W`, `±10°/±7°`), 5-tap **AMD FidelityFX CAS** (`ON / SPLIT / OFF`), sonar ring, and beacon proximity lock-on glow.
  - **Pass 2 (Camera-Space PBR Cockpit)**: Depth-isolated Draco-compressed *Titanfall 2* Vanguard (BT-7274) and IMC Cold-Steel Titan `.glb` cockpits (`16,093` tris, 2K PBR, weathered HOTAS), real-time **`16×9` background light coupling + PMREM IBL**, two-timescale stick/chassis hydraulic lag, and collision crimson interior bounce.
  - **Pass 3 (Diegetic Visor HUD & Mandatory Input OSD)**: Top beacon yaw compass, 10-segment shield bar, live keyboard/mouse Input OSD, 11-sector Deployment Modal (6 calibrated *Titanfall 2* captures + 5 Blender Cycles metric-depth sectors), and `[H]` engineering telemetry drawer (Render/Neural FPS, Chunk ms, Buffer depth, orthogonal Link RTT vs. Stream E2E Ack, Frame Gap, Bandwidth/Drops).

---

## Quick Start

### 1. Local Environment Setup (Python + Node.js)
```bash
git clone https://github.com/DIO-KONG/CSC4140-Titan-Neural-Recon.git
cd CSC4140-Titan-Neural-Recon

# Python 3.12 workspace venv (used by offline mock server, validator, and pytest)
python3.12 -m venv .venv
./.venv/bin/pip install -r requirements-local.txt

# WebGL2 + Three.js + Vite + TypeScript frontend (Node >= 20)
cd client && npm install && cd ..
```

### 2. Offline Play / TA Local Evaluation (0 Cloud GPU Required)
Start the protocol-complete local mock server in Terminal 1:
```bash
./.venv/bin/python scripts/mock_server.py --port 30000 --fps 16
```
Start the 60 FPS WebGL2 frontend in Terminal 2:
```bash
cd client && npm run dev
```
Open **`http://localhost:5173/`** in Chrome/Edge (connects automatically to `ws://127.0.0.1:30000/v1/realtime_video/generate`, or pass `?ws=wss://colab.diokong.com/v1/realtime_video/generate` when the live cloud GPU node is online).

### 3. Live Cloud GPU Streaming & Standalone Single-GPU Server Setup

> **Note for TAs / Graders without an RTX PRO 6000 (96 GB) or RTX 5090 (32 GB)**:  
> If the TA grading team does not have access to an RTX PRO 6000 / 32 GB+ Blackwell GPU, please email **Wenhao Huang (`wenhaohuang1@link.cuhk.edu.cn`)** to schedule a grading time window. I will pre-warm and host the live GPU streaming backend on **`wss://colab.diokong.com/v1/realtime_video/generate`** ahead of time, so you only need to run the local frontend (`cd client && npm run dev`) and open **`http://localhost:5173/?ws=wss://colab.diokong.com/v1/realtime_video/generate`** in Chrome/Edge with zero cloud GPU setup.

#### Option A — Reproducible Standalone Linux GPU Server (Generic, No Personal Drive/Tunnel Required)
On any Linux machine with a `>= 32 GB` Blackwell/Ada/Hopper GPU (e.g., RTX 5090, RTX PRO 6000, H100), install `kaarelkaarelson/lingbot-world-v2-realtime`, `Robbyant/lingbot-map`, and `pip install -r requirements-server.txt`, download weights from Hugging Face (`robbyant/lingbot-world-v2-1.3b-causal-fast`, shared T5/VAE from `robbyant/lingbot-world-v2-14b-causal-fast`, and `robbyant/lingbot-map-v2-base-streaming` via `HF_TOKEN`), and launch the standalone server directly:
```bash
./.venv/bin/python -m server.ws_server \
  --backend lingbot \
  --recon-backend lingbot_map2 \
  --lingbot-repo /path/to/lingbot-world-v2-realtime \
  --ckpt-dir /path/to/lingbot-world-v2-1.3b-causal-fast \
  --assets-dir /path/to/lingbot-world-v2-14b-causal-fast \
  --map2-repo /path/to/lingbot-map \
  --map2-weights /path/to/lingbot-map-v2-base-streaming \
  --host 0.0.0.0 --port 30000 \
  --quality 76 --use-raw-first-frame
```
Then connect the local frontend to `http://localhost:5173/?ws=ws://<SERVER_IP>:30000/v1/realtime_video/generate` (run `./.venv/bin/python -m server.ws_server --help` for all options).

#### Option B — Personal Colab G4 Reference Helpers (Non-Portable Ops Scripts)
The files under `scripts/colab/` (such as [`scripts/colab/csc4140_g4_server.ipynb`](scripts/colab/csc4140_g4_server.ipynb), `bootstrap_g4.sh`, and `start_tunnel.py`) are **Wenhao's personal Colab G4 deployment helpers** referencing his private Google Drive weight cache and personal Cloudflare Named Tunnel (`colab.diokong.com`). They are retained for operational transparency (see [`docs/wenhao/01_COLAB_ENVIRONMENT_SETUP.md`](docs/wenhao/01_COLAB_ENVIRONMENT_SETUP.md)); external graders reproducing the server on their own hardware should use the generic `python -m server.ws_server` workflow in **Option A** above.

### 4. Automated Verification Suite
```bash
./.venv/bin/pytest                                  # 67 backend/protocol/recon/gameplay tests
./.venv/bin/python scripts/validate_first_frame.py assets/first_frames/*.yaml  # 11/11 calibrated 16:9 sector bundles
cd client && npm test && npm run build              # 9 Vitest CG math tests + TypeScript/Vite build
```

---

## Controls

| Input | Action |
| :--- | :--- |
| `W / A / S / D` + `Shift` | Move / Sprint (`Q / E` vertical elevation) |
| Mouse (Click to lock) | Camera look ($SE(3)$ yaw/pitch, `24°/s` stability envelope) |
| `SPACE` | Sonar pulse scan & capture in-range 3D Recon Beacon |
| `R` / `Shift + R` | Hot-reset into 11-Sector Deployment Modal / Instant `<1 s` in-place reset |
| `G` | Open Sector & Chassis Deployment Modal |
| `T` | Switch Titan cockpit (`BT-7274 Vanguard` / `IMC Cold-Steel`) |
| `L` | Cycle lighting coupling ablation (`HYBRID / COUPLED / BUILTIN`) |
| `V` / `C` | Cycle 5-tap AMD FidelityFX CAS (`ON / SPLIT / OFF`) |
| `H` | Toggle Engineering Telemetry Drawer (`FPS`, `Chunk ms`, `Link RTT`, `Stream E2E`, `Buf`) |

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| `server/` | Cloud `LingBot-World 2.0` runner, `LingBot-Map 2.0` Option A 3D recon, `GameLoopManager`, and `ws_server.py` |
| `client/` | 60+ FPS WebGL2/Three.js 4-pass CG frontend (`camera_se3`, `ring_buffer`, `background_pass`, `foreground_pass`, `radar_pass`, `light_sampler`, `hud`) |
| `assets/first_frames/` | 11 calibrated `832×464` (`hFOV=90°`) first-frame sector bundles (6 *Titanfall 2* + 5 Blender Cycles with `float16` metric Z-depth) |
| `benchmarks/` | Raw measured Colab G4 throughput, latency, VRAM, Option A validation, and A/B ablation logs |
| `docs/report/` | 6-page SIGGRAPH technical report (`main.tex`, `main.pdf`, figures) |
| `docs/protocol.md` | Client–server WebSocket + MessagePack wire contract (v0.2) |
| `scripts/` | Offline `mock_server.py`, `validate_first_frame.py`, `plot_benchmarks.py`, and Colab deployment scripts |
| `tests/` | Automated Python unit & integration tests (`pytest`) |
| `CONTRIBUTION.md` | Verifiable Git/PR-backed per-member contribution statement |
| `AI_Usage_Log.md` | Transparent disclosure of AI coding assistants, asset pipelines, and manual engineering fixes |

---

## License & Attribution
- Upstream models `robbyant/lingbot-world-v2-1.3b-causal-fast`, `kaarelkaarelson/lingbot-world-v2-realtime`, and `LingBot-Map 2.0` are used strictly for non-commercial academic research under **CC BY-NC-SA 4.0**.
- Titan cockpit base geometry and retail PBR textures derive from Respawn Entertainment's *Titanfall 2* strictly for non-commercial coursework research (see [`client/public/models/ATTRIBUTION.md`](client/public/models/ATTRIBUTION.md)); Blender environment materials and HDRIs are CC0 from Poly Haven.
