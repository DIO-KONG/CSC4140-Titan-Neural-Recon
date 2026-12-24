# CSC4140 Final Project — Oral Defense & Live Q&A Cheatsheet

> **Usage**: Every team member should know the **30-second high-level system pitch** plus all exact derivations, coordinate conventions, and real measured numbers in their section below. Zero fabricated metrics — every number cites a real file in `benchmarks/`.

---

## 0. 30-Second Team Pitch (All Members)
- **Problem**: Causal world models (`LingBot-World 2.0`, `832×464 @ 16–20 FPS`) output only 2D RGB video with **no Z-buffer**, **1.0–1.5 s control-to-pixel latency**, and **12.6% Action-Geometry Slip**. Naive world-space 3D props slide across the ground; naive 4× optical-flow interpolation worsens interactive latency.
- **Solution (Hybrid Pathway A+B)**: Cloud Colab G4 (`RTX PRO 6000 96 GB`) runs `LingBot-World 2.0` + colocated `LingBot-Map 2.0` (Option A bounded-FOV 3D recon) + config-driven `GameLoopManager`, streaming via Cloudflare Named Tunnel (`wss://colab.diokong.com`, MessagePack v0.2) to a decoupled **60 FPS WebGL2 + Three.js 4-pass CG frontend** featuring a camera-space *Titanfall 2* PBR cockpit, fragment-shader Homography (`H = K ΔR K⁻¹`), 5-tap AMD FidelityFX CAS, `16×9` real-time light coupling, and an embedded 3D point-cloud radar.

---

## 1. Member A (Wenhao) — Cloud Engine, 3D Reconstruction & Systems

### Key Measured Numbers (Verbatim from `benchmarks/`)
| Metric | Real Measured Value | Source File |
| :--- | :--- | :--- |
| Steady-state G4 World Engine | **`19.18 FPS` (`0.834 s/chunk`, `p99-p50 = 5.9 ms`, `3.20×` paper)** | `benchmarks/phase0_accessibility_report.md` |
| 120 s Stress Test Stability | **`154 chunks / 2332 frames / 7 rollouts`, `0` underruns/drops/OOM** | `benchmarks/phase0_accessibility_report.md` |
| Control-to-Pixel Latency | **`onset p50 = 1437 ms` / `visible p50 = 1537 ms` (`n = 48`)** | `benchmarks/phase0_accessibility_report.md` |
| Transport Throughput | **`cloudflared 6.17–14.82 Mbps` vs `colab ssh 0.14–0.38 Mbps` (`17.8×`)** | `benchmarks/g4_ws_e2e.json`, `ablation_codec_*.json` |
| Colocated `LingBot-Map 2.0` Cost | **`96.81 ms/KF` (`p50`), `+10.47 GB VRAM`, `83.9%` voxel consensus** | `benchmarks/g4_lingbot_map2_probe.json` |
| Action-Geometry Slip | **`12.6%` (`Sim(3) ATE = 0.7421` over `5.9043` cmd path)** | `benchmarks/g4_lingbot_map2_probe.json` |
| Zero-Tail Causal VAE Fastpath | **`2669.1 ms` (down from `38–81 s`), `mean_diff = 1.20e-4` (bf16 ULP)** | `benchmarks/g4_v2_ablation_report.md` |
| Intro Sweep Ablation (Idle) | **ON: `d_ref=0.1995`, `2450` pts vs OFF: `-42.7%` scale, `-72.9%` pts (`663`), obs lost (`8.0`)** | `benchmarks/ablation_intro_sweep_{on,off}_idle.json` |
| Raw First-Frame Anchor | **`+13.46%` consensus points (`2683 -> 3044`) at `+0.10 GB` VRAM** | `benchmarks/g4_v2_ablation_report.md` |
| Option A Bounded-FOV Refactor | **Steady `recon_ms = 847–862 ms`, `6` updates (`+50%`), `+18.7%` consensus (`3184`), tracks yaw `+50.7°` (`51.8%` beyond init FOV)** | `benchmarks/g4_optionA_validation_report.md` |
| Hot Reset Latency | **`349.5 ms` (`g4_diokong_dual_stream_e2e.json`) / `639.8 ms` (`g4_ws_e2e.json`)** | `benchmarks/g4_diokong_dual_stream_e2e.json` |

### Tough Q&A — Member A
1. **Q: Why did you need a 1.0 s intro calibration sweep before handing control to the player?**
   - **A**: `LingBot-Map 2.0` estimates scene scale `d_ref` over its first 8 frames. If a player sits idle at spawn, visual baseline is near zero (`0.012`), causing `-42.7%` scale collapse, `-72.9%` fewer consensus voxels, and complete obstacle loss (`nearest_obstacle_dist = 8.0`). Our scripted 1.0 s sweep guarantees deterministic parallax, lifting consensus points **3.70×** (`2450` vs `663`).
2. **Q: Why did you replace the global incremental point cloud with Option A?**
   - **A**: Two real failure modes we caught by back-projecting G4 point clouds: (a) keyframe queue backlog locked `100%` of points inside the initial `±45°` FOV even when turning; (b) dense near-ground pixels consumed the 2000-point budget, leaving the upper canopy empty `(0,0,0)`. Option A drops stale keyframes, culls to a 4-step bounded FOV (`radius <= 4.0*d_ref`, `±15°` margin), and uses spherical `(az × el)` stratified sampling — dropping steady-state `recon_ms` to `847–862 ms` and tracking yaw to `+50.7°` with full `3×3` plane coverage.
3. **Q: How does `LingBot-Map 2.0` avoid false collisions on floors or tree leaves?**
   - **A**: Collision checks run strictly in a forward torso elevation band (`torso_height_half_dref = 0.18`, excluding floor & sky) using high-confidence multi-view consensus voxels (`hit >= 2`, `collision_conf_threshold = 1.5`), mapped smoothly between `front_warn_dref = 0.32` and `front_crit_dref = 0.14`.

---

## 2. Member B — 60 FPS WebGL2 CG Frontend & Shaders

### Core Equations You Must Be Able to Write on a Whiteboard
1. **OpenCV Camera-to-World Rotation** (`client/src/core/camera_se3.ts`, `+X` right, `+Y` down, `+Z` forward):
   $$R_{\text{c2w}}(\psi,\theta) = R_y(\psi) R_x(\theta) = \begin{bmatrix} \cos\psi & \sin\psi\sin\theta & \sin\psi\cos\theta \\ 0 & \cos\theta & -\sin\theta \\ -\sin\psi & \cos\psi\sin\theta & \cos\psi\cos\theta \end{bmatrix}$$
   - Server angular speed limit: $|\dot{\psi}|, |\dot{\theta}| \le 45^\circ/\text{s} = \pi/4\text{ rad/s}$.
   - Residual mouse backlog decays exponentially ($\tau = 55\text{ ms}$, capped at $0.22\text{ rad}$) to prevent post-release camera drift.
2. **OpenCV $\to$ Three.js (OpenGL) Basis Similarity Transform** (`client/src/render/radar_pass.ts`):
   $$B = \mathrm{diag}(1, -1, -1, 1), \quad \det(B_3) = +1, \quad B^{-1} = B$$
   $$\mathbf{p}_{\text{gl}} = (x, -y, -z)^\top, \quad T_{\text{gl}} = B\,T_{\text{cv}}\,B^{-1}$$
   - Preserves right-handedness, maps OpenCV forward `+Z` $\to$ Three.js `-Z`, and OpenCV up `-Y` $\to$ Three.js `+Y`.
3. **Per-Fragment Rotational Homography Latency Hiding** (`client/src/render/background_pass.ts`):
   $$\Delta R = R_{\text{ack}}^\top R_{\text{local}}, \qquad \mathbf{d}_{\text{ack}} = \Delta R\,\mathbf{d}_{\text{local}}$$
   $$u_{\text{src}} = f_x \frac{d_{\text{ack},x}}{d_{\text{ack},z}} + 0.5, \qquad v_{\text{src}} = f_y \frac{d_{\text{ack},y}}{d_{\text{ack},z}} + 0.5$$
   - Computed **per fragment** (not at 4 quad vertices!) to eliminate diagonal projective interpolation folding across the two triangles of the fullscreen quad.
   - Clamped to $\pm 16^\circ$ yaw / $\pm 11^\circ$ pitch so extreme lag never tears past cockpit pillars.
4. **5-Tap AMD FidelityFX CAS** (`client/src/render/background_pass.ts`):
   - Evaluates 4-neighbor min/max $(\mathbf{m}, \mathbf{M})$, computes contrast-adaptive weight $\mathbf{w} = -\sqrt{\mathrm{clamp}(\min(\mathbf{m}, 1-\mathbf{M})/\mathbf{M})} / \mathrm{mix}(8, 5, s)$ to sharpen edges on $832\times464$ video without ringing flat regions; verifiable live via `[V]` split-screen.
5. **16×9 Light Coupling + Two-Timescale Diegetic Lag** (`light_sampler.ts`, `foreground_pass.ts`):
   - Downsamples decoded `ImageBitmap` to `16×9` pixels (`< 0.2 ms` CPU) every 4th frame -> extracts sky tint, ground bounce, and brightest key-light vector smoothed via EMA ($\alpha = 0.16$) -> feeds Three.js `HemisphereLight`, `DirectionalLight`, and `PMREMGenerator` `RoomEnvironment` IBL (`[L]` toggles `HYBRID / COUPLED / BUILTIN`).
   - Controls (`Joystick_Pivot` $k=22\text{ s}^{-1}$, `Throttle_Pivot` $k=18\text{ s}^{-1}$) react in ~45 ms while the heavy mech chassis lags hydraulically ($k=4.2\text{ s}^{-1}$, ~240 ms) to psychophysically absorb cloud generation latency.
6. **Offscreen Circular Point-Sprite 3D Radar** (`radar_pass.ts`):
   - Renders `points_xyz`, camera frustum, range rings, and trajectory trail into a `256×256` `WebGLRenderTarget` (`gl_PointSize = clamp(uPointScale / max(-mvPos.z, 0.25), 2.4, 6.5)`, discarding `dot(d, d) > 0.25` for anti-aliased circles) and binds that texture onto the GLB cockpit's recessed `Radar_Screen_Mount` plane.
   - **Important WebGL2 pitfall avoided**: Do NOT call `renderer.setViewport(0, 0, rtSize, rtSize)` when rendering to an offscreen `WebGLRenderTarget` on HiDPI displays (`devicePixelRatio > 1`), because Three.js multiplies viewport by DPR and clips the RT!

### Tough Q&A — Member B
1. **Q: Why does Pass 2 call `renderer.clearDepth()` instead of depth-compositing with the neural background?**
   - **A**: `LingBot-World` outputs only 2D RGB pixels with no per-frame Z-buffer, and our cockpit is strictly a camera-local near-field enclosure (`z ∈ [-1.3, -0.25] m`). Calling `clearDepth()` guarantees zero Z-fighting while rendering crisp MSAA 60 FPS PBR geometry cleanly on top of the homography-warped neural quad.
2. **Q: Why didn't you use RIFE/DLSS to turn 16 FPS into 60 FPS?**
   - **A**: Optical-flow interpolation (RIFE) needs future frames, adding `60–120 ms` of extra latency on top of our `1.5 s` causal budget and smearing thin edges. Instead, our render loop runs natively at `60–100+ FPS` via `AsyncFramePacer` (epoch-safe ring buffer, cap=4) + per-fragment Homography + instant 60 Hz cockpit/HUD/radar rendering.

---

## 3. Member C — Closed-Loop Gameplay, Calibrated Assets & Evaluation

### Key Facts & Engineering Decisions
1. **Why Blender 4.2 Cycles for First Frames (`assets/first_frames/level_01..05`)?**
   - AIGC images lack calibrated pinhole intrinsics and metric depth. Each of our 5 sectors (`Dusk Canyon Ruins`, `IMC Industrial Corridor`, `Frontier Outpost`, `Overgrown Atrium`, `Night Neon Depot`) is rendered in Blender Cycles with exact `832×464` (`16:9`), `hFOV = 90°`, `roll = 0°`, `pitch = 0°`, `cam_z = 2.0 m` AND paired with exact OpenEXR-extracted `float16` metric Z-depth (`*_depth.npy`) + v0.2 YAML gameplay config, verified by `scripts/validate_first_frame.py` (5/5 PASS, 0 warnings).
   - Notice **Mist Pass vs. Volume Cube**: Using Cycles Compositor Mist Pass instead of a world volume mesh cube delivers volumetric atmospheric haze while keeping raw OpenEXR metric Z-depth 100% uncorrupted!
2. **Closed-Loop State Machine (`server/game_loop.py`)**:
   - Config-driven per-level YAML defines HP, timer, collision risk threshold, cooldown, 3 beacons, exploration bonuses, and dynamic `stage_prompts` that automatically evolve the world's lighting/weather when beacons are locked via `[SPACE]` pulse scan (protected by spatial-novelty distance check so players cannot spam scans in place).
   - Soft-collision deducts Titan shield with `1.2 s` invulnerability cooldown rather than hard-locking player camera controls (preventing fights against 12.6% neural drift).
   - Complete win/loss settlement modal + `FREE ROAM` post-victory mode + `< 1 s` `[R]` hot reset.
3. **Mandatory Demo Verification (`Project.pdf` Compliance)**:
   - Bottom-left **Live Input OSD** (`#input-osd`) lights up `WASDQE / SHIFT / PULSE / R` keys and displays real-time 60 Hz mouse look velocity directly in the 1.0× unedited demo recording.
   - Dual Draco-compressed *Titanfall 2* cockpits (`vanguard` `0.427 MiB`, `imc_heavy` `0.444 MiB`) are toggleable live via `[T]` and selectable in the `[G]` 5-level Deployment Modal, with full academic fair-use attribution in `client/public/models/ATTRIBUTION.md`.

### Tough Q&A — Member C
1. **Q: How do you prevent players from beating the game by standing still and pressing `Space` 3 times?**
   - **A**: `GameLoopManager` enforces BOTH a `3.0 s` scan cooldown AND a **spatial-novelty displacement gate** (`min_scan_novelty_dist`) using the live `pose_map_c2w` / `explored_ratio` trajectory — players must physically navigate new areas of the neural world before the next beacon lock succeeds.
2. **Q: How do you ensure reproducibility when teammates or TAs test offline without Colab GPUs?**
   - **A**: Every protocol v0.2 field (`frame`, `map_update`, `game_state`, `composite_input`, `reset`) is mirrored identically in `scripts/mock_server.py`, and real Colab G4 sessions can be replayed offline via `--replay recordings/.../recording.msgpack`. All automated tests (`59 pytest` + `7 Vitest` + `5 first-frame checks`) run in `< 6 s` with zero cloud dependency.
