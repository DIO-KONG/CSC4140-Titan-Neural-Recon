import './style.css';
import * as THREE from 'three';
import { CameraSE3Controller } from './core/camera_se3.ts';
import { AsyncFramePacer } from './core/ring_buffer.ts';
import { RealtimeWsClient } from './net/ws_client.ts';
import type { CasMode, CockpitVariant, LevelSummary, LightingMode } from './protocol.ts';
import { BackgroundPass } from './render/background_pass.ts';
import { CockpitForegroundPass } from './render/foreground_pass.ts';
import { BackgroundLightSampler } from './render/light_sampler.ts';
import { RadarPass } from './render/radar_pass.ts';
import { HUDController } from './ui/hud.ts';

/**
 * 4-Pass Hybrid 60 FPS CG Frontend Entrypoint (`client/src/main.ts`):
 *   Pass 0 (Offscreen): 3D Point-Cloud Radar (`OpenCV -> Three.js` basis transform B = diag(1,-1,-1))
 *                       rendered into a 256x256 WebGLRenderTarget with circular point-sprite GLSL.
 *   Pass 1: Fullscreen neural video quad + fragment-shader Homography (H = K * DeltaR * K^-1) +
 *           5-tap AMD FidelityFX CAS (with live split-screen mode) + scan-pulse wave post-FX.
 *   Pass 2: Camera-space 3D Titanfall 2 `.glb` cockpit (`clearDepth()`, PBR Hemisphere+Key coupled
 *           to 16x9 background frame + built-in interior fill + PMREM IBL, instant joystick/throttle
 *           vs heavy hydraulic chassis lag, and embedded center-console circular radar screen).
 *   Pass 3: Non-blocking Titanfall tactical DOM HUD, live Demo Input OSD, & closed-loop modals.
 */

const params = new URLSearchParams(window.location.search);
const queryWs = params.get('ws');
const envWs = (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_WS_URL;
const defaultWsUrl = queryWs || envWs || 'ws://127.0.0.1:30000/v1/realtime_video/generate';

const canvas = document.querySelector<HTMLCanvasElement>('#webgl-canvas')!;
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.autoClear = false;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.12;
renderer.setClearColor(0x060a12, 1.0);

const backgroundPass = new BackgroundPass(window.innerWidth, window.innerHeight);
const foregroundPass = new CockpitForegroundPass(window.innerWidth, window.innerHeight, renderer);
const radarPass = new RadarPass();
const lightSampler = new BackgroundLightSampler();
const framePacer = new AsyncFramePacer(16, 18);
const cameraCtrl = new CameraSE3Controller();

// Bind offscreen 3D point-cloud radar texture directly to cockpit center-console display shader
foregroundPass.setRadarTexture(radarPass.texture);

// Apply optional URL overrides for live comparison & automated screenshot inspection
const initChassis = (params.get('cockpit') as CockpitVariant) || 'vanguard';
const customModel = params.get('model') || undefined;
const initLighting = params.get('lighting') as LightingMode | null;
if (initLighting && ['hybrid', 'coupled', 'builtin'].includes(initLighting)) {
  foregroundPass.lightingMode = initLighting;
}
const initCas = params.get('cas') as CasMode | null;
if (initCas && ['on', 'split', 'off'].includes(initCas)) {
  backgroundPass.casMode = initCas;
}
void foregroundPass.loadVariant(initChassis, customModel).then(() => syncAllToggles());

let latestCollisionRisk = 0.0;
const demoRiskParam = params.get('demo_risk');
const demoRiskOverride =
  demoRiskParam !== null && Number.isFinite(Number(demoRiskParam))
    ? Math.max(0, Math.min(1, Number(demoRiskParam)))
    : null;
const demoPulseParam = params.get('demo_pulse');
const demoPulseOverride =
  demoPulseParam !== null && Number.isFinite(Number(demoPulseParam))
    ? Math.max(0, Math.min(1, Number(demoPulseParam)))
    : null;
const demoProxParam = params.get('demo_prox');
const demoProxOverride =
  demoProxParam !== null && Number.isFinite(Number(demoProxParam))
    ? Math.max(0, Math.min(1, Number(demoProxParam)))
    : null;
const demoLockOverride = params.get('demo_lock') === '1';
if (demoRiskOverride !== null) {
  latestCollisionRisk = demoRiskOverride;
}
let latestBeaconProximity = demoProxOverride ?? 0.0;
let latestBeaconInRange = demoLockOverride;
let latestBeaconXyz: [number, number, number] | null = null;
let renderFrameCount = 0;
let renderFpsTimerMs = performance.now();
let measuredRenderFps = 0;
let lastTickMs = performance.now();
let lastControlSendMs = 0;
let scanPulseStartedMs = -1e9;
const SCAN_PULSE_DURATION_MS = 900;
let pulseKeyFlashUntilMs = 0;
let previewHasStaticFrame = false;

function syncAllToggles(): void {
  hud.syncToggles({
    mode: cameraCtrl.mode,
    casMode: backgroundPass.casMode,
    cockpitOn: foregroundPass.visible,
    chassis: foregroundPass.activeVariant,
    lightingMode: foregroundPass.lightingMode,
    modelLabel: foregroundPass.loadedLabel,
  });
  radarPass.updateBeacon(latestBeaconXyz, latestBeaconProximity, latestBeaconInRange, activeFactionAccentHex());
}

function triggerScanPulse(): void {
  const now = performance.now();
  scanPulseStartedMs = now;
  pulseKeyFlashUntilMs = now + 260;
  if (wsClient.isOpen) {
    wsClient.sendAbility('radar_pulse');
  }
}

function activeFactionAccentHex(): number {
  return foregroundPass.activeVariant === 'imc_heavy' ? 0x38d6ff : 0xff9d1c;
}

function triggerReset(openModal = true): void {
  const now = performance.now();
  latestCollisionRisk = 0.0;
  latestBeaconProximity = demoProxOverride ?? 0.0;
  latestBeaconInRange = demoLockOverride;
  latestBeaconXyz = null;
  cameraCtrl.clearInputs();
  framePacer.clear();
  radarPass.clear();
  wsClient.resetStreamDiagnostics();
  hud.clearError();
  hud.hideSettlement();
  if (openModal && document.pointerLockElement === canvas) {
    document.exitPointerLock();
  }
  hud.triggerNeuralBoot(foregroundPass.activeVariant);
  cameraCtrl.resetAll(now);
  const eventId = wsClient.nextEventId();
  wsClient.sendMsgpack({
    type: 'reset',
    event_id: eventId,
    reason: 'user_reset',
  });
  if (openModal) {
    hud.setMissionModalOpen(true);
  }
}

async function deploySelectedLevel(level: LevelSummary, chassis: CockpitVariant): Promise<void> {
  if (chassis !== foregroundPass.activeVariant) {
    await foregroundPass.loadVariant(chassis);
  }
  hud.setPreviewSectorTitle(level.title);
  hud.triggerNeuralBoot(chassis);
  let firstFrameBytes: Uint8Array | null = null;
  try {
    const resp = await fetch(level.preview);
    if (resp.ok) {
      const buf = await resp.arrayBuffer();
      firstFrameBytes = new Uint8Array(buf);
      // Also preview the crisp level image immediately while waiting for WS frames
      if (params.get('preview_bg')) {
        await loadPreviewBackdrop(level.preview);
      }
    }
  } catch (err) {
    console.warn('[main] Could not fetch level first_frame bytes:', err);
  }
  wsClient.setLevelConfig(level.id, level.prompt, firstFrameBytes);
  framePacer.clear();
  radarPass.clear();
  hud.clearError();
  hud.hideSettlement();
  wsClient.connect();
  syncAllToggles();
}

const hud = new HUDController(defaultWsUrl, {
  onConnectUrl: (url) => {
    framePacer.clear();
    radarPass.clear();
    hud.clearError();
    hud.hideSettlement();
    wsClient.connect(url);
  },
  onToggleMode: () => {
    cameraCtrl.mode = cameraCtrl.mode === 'se3_pose' ? 'camera_actions' : 'se3_pose';
    syncAllToggles();
  },
  onToggleCas: () => {
    backgroundPass.cycleCasMode();
    syncAllToggles();
  },
  onToggleCockpit: () => {
    foregroundPass.visible = !foregroundPass.visible;
    syncAllToggles();
  },
  onCycleChassis: () => {
    const next = foregroundPass.cycleVariant();
    hud.triggerNeuralBoot(next);
    setTimeout(syncAllToggles, 250);
    syncAllToggles();
  },
  onCycleLighting: () => {
    foregroundPass.cycleLightingMode();
    syncAllToggles();
  },
  onTriggerScan: () => triggerScanPulse(),
  onReset: () => triggerReset(true),
  onDeployLevel: (lvl, chassis) => {
    void deploySelectedLevel(lvl, chassis);
  },
  onFreeRoam: () => {
    if (wsClient.isOpen) {
      wsClient.sendAbility('free_roam');
    }
  },
});

if (params.get('hud') === 'expanded') {
  hud.toggleDrawer(true);
}
syncAllToggles();

const wsClient = new RealtimeWsClient(defaultWsUrl, {
  onStatusChange: (status, detail) => hud.setStatus(status, detail),
  onHealth: (health, err) => hud.setHealth(health, err),
  onReady: (msg) => {
    hud.clearError();
    framePacer.setTargetFps(msg.fps || 16);
    backgroundPass.setVideoResolution(msg.width || 832, msg.height || 464);
    cameraCtrl.resetAll(performance.now());
  },
  onError: (msg) => hud.showError(msg.code, msg.message),
  onFrame: (msg) => {
    if (params.get('preview_bg')) return; // Keep static preview backdrop during lighting inspection
    framePacer.enqueueEncoded({
      imageBytes: msg.image_bytes,
      format: msg.format || 'webp',
      frameId: msg.frame_id,
      ackEventId: msg.ack_event_id ?? 0,
      poseC2W: msg.pose_c2w,
      chunkGenMs: msg.telemetry?.chunk_gen_ms,
      encodeMs: msg.telemetry?.encode_ms,
    });
  },
  onMapUpdate: (msg) => {
    const rawRisk = Number(msg.collision_risk ?? 0);
    const effRisk = demoRiskOverride !== null ? Math.max(demoRiskOverride, rawRisk) : rawRisk;
    latestCollisionRisk = effRisk;
    const effMsg = demoRiskOverride !== null ? { ...msg, collision_risk: effRisk } : msg;
    radarPass.ingestMapUpdate(effMsg);
    hud.updateMapTelemetry(effMsg);
  },
  onGameState: (msg) => {
    const active = msg.status === 'playing' && !msg.free_roam && Array.isArray(msg.active_beacon_xyz);
    const rawProx = active ? Math.max(0, Math.min(1, Number(msg.beacon_proximity ?? 0))) : 0.0;
    const rawLock = active && Boolean(msg.beacon_in_range);
    latestBeaconProximity = demoProxOverride !== null ? Math.max(demoProxOverride, rawProx) : rawProx;
    latestBeaconInRange = demoLockOverride || rawLock;
    latestBeaconXyz = active ? (msg.active_beacon_xyz as [number, number, number]) : null;
    radarPass.updateBeacon(latestBeaconXyz, latestBeaconProximity, latestBeaconInRange, activeFactionAccentHex());
    hud.updateGameState(
      demoProxOverride !== null || demoLockOverride
        ? {
            ...msg,
            beacon_proximity: latestBeaconProximity,
            beacon_in_range: latestBeaconInRange,
          }
        : msg
    );
  },
});

// Load Blender-rendered 5-level catalog for the deployment modal
fetch('/levels/index.json')
  .then((r) => (r.ok ? r.json() : []))
  .then((levels: LevelSummary[]) => {
    if (Array.isArray(levels) && levels.length > 0) {
      hud.setLevels(levels);
      const previewBg = params.get('preview_bg');
      if (previewBg) {
        const matched = levels.find((l) => l.preview === previewBg);
        if (matched) hud.setPreviewSectorTitle(matched.title);
      }
      if (params.get('levels') === '1') {
        hud.setMissionModalOpen(true);
      }
    }
  })
  .catch(() => {});

if (params.get('boot') === '1') {
  hud.triggerNeuralBoot(initChassis);
}

// Optional static photorealistic first-frame backdrop (`?preview_bg=/levels/level_01_dusk_ruins.png`)
// Allows offline visual comparison of 16x9 light coupling & CAS split-screen against Blender Cycles renders.
async function loadPreviewBackdrop(url: string): Promise<void> {
  try {
    const resp = await fetch(url);
    if (!resp.ok) return;
    const blob = await resp.blob();
    const bmp = await createImageBitmap(blob);
    backgroundPass.setVideoResolution(bmp.width, bmp.height);
    backgroundPass.texture.image = bmp;
    backgroundPass.texture.needsUpdate = true;
    previewHasStaticFrame = true;
    // Pump light sampler so EMA settles immediately on the chosen backdrop
    for (let i = 0; i < 18; i++) {
      lightSampler.sampleIfDue(bmp, 1);
    }
  } catch (err) {
    console.warn('[main] preview_bg load failed:', err);
  }
}

const previewBgUrl = params.get('preview_bg');
if (previewBgUrl) {
  void loadPreviewBackdrop(previewBgUrl);
}

const MOVEMENT_KEYS = new Set([
  'W',
  'A',
  'S',
  'D',
  'Q',
  'E',
  'SHIFT',
  'J',
  'L',
  'I',
  'K',
  'ARROWLEFT',
  'ARROWRIGHT',
  'ARROWUP',
  'ARROWDOWN',
]);

function sendControlNow(nowMs: number): void {
  if (!wsClient.isOpen || cameraCtrl.isCalibrating(nowMs)) return;
  const payload = cameraCtrl.buildEventMessage(() => wsClient.nextEventId(), nowMs);
  if (payload) {
    wsClient.sendMsgpack(payload);
  }
}

canvas.addEventListener('click', () => {
  if (hud.isModalOpen()) return;
  if (document.pointerLockElement !== canvas) {
    canvas.requestPointerLock();
  }
});

document.addEventListener('pointerlockchange', () => {
  const locked = document.pointerLockElement === canvas;
  hud.setPointerLocked(locked);
  if (!locked) {
    cameraCtrl.clearInputs();
  }
});

document.addEventListener('mousemove', (ev: MouseEvent) => {
  if (document.pointerLockElement !== canvas) return;
  cameraCtrl.accumulateMouse(ev.movementX, ev.movementY, performance.now());
});

window.addEventListener('keydown', (ev: KeyboardEvent) => {
  if (ev.target instanceof HTMLInputElement || ev.target instanceof HTMLTextAreaElement) return;
  const code = ev.code;
  const key = ev.key.toUpperCase();

  if (code === 'Space') {
    ev.preventDefault();
    if (!ev.repeat && !hud.isModalOpen()) triggerScanPulse();
    return;
  }
  if (key === 'R') {
    if (!ev.repeat) triggerReset(!ev.shiftKey);
    return;
  }
  if (key === 'H' || code === 'Tab') {
    ev.preventDefault();
    if (!ev.repeat) hud.toggleDrawer();
    return;
  }
  if (key === 'G') {
    if (!ev.repeat) hud.setMissionModalOpen(!hud.isModalOpen());
    return;
  }
  if (key === 'T') {
    if (!ev.repeat) {
      const next = foregroundPass.cycleVariant();
      hud.triggerNeuralBoot(next);
      setTimeout(syncAllToggles, 250);
      syncAllToggles();
    }
    return;
  }
  if (key === 'L') {
    if (!ev.repeat) {
      foregroundPass.cycleLightingMode();
      syncAllToggles();
    }
    return;
  }
  if (key === 'C') {
    if (!ev.repeat) {
      backgroundPass.casMode = backgroundPass.casMode === 'off' ? 'on' : 'off';
      syncAllToggles();
    }
    return;
  }
  if (key === 'V') {
    if (!ev.repeat) {
      backgroundPass.casMode = backgroundPass.casMode === 'split' ? 'on' : 'split';
      syncAllToggles();
    }
    return;
  }
  if (key === 'M') {
    if (!ev.repeat) {
      cameraCtrl.mode = cameraCtrl.mode === 'se3_pose' ? 'camera_actions' : 'se3_pose';
      syncAllToggles();
    }
    return;
  }
  if (key === 'F') {
    if (!ev.repeat) {
      foregroundPass.visible = !foregroundPass.visible;
      syncAllToggles();
    }
    return;
  }

  if (hud.isModalOpen()) return;
  if (MOVEMENT_KEYS.has(key) && cameraCtrl.handleKeyDown(key) && !ev.repeat) {
    if (cameraCtrl.mode === 'camera_actions') {
      sendControlNow(performance.now());
    } else {
      // Let the next 60 Hz frame run `cameraCtrl.step()` first so the immediate packet carries non-zero velocity
      lastControlSendMs = 0;
    }
  }
});

window.addEventListener('keyup', (ev: KeyboardEvent) => {
  if (ev.target instanceof HTMLInputElement || ev.target instanceof HTMLTextAreaElement) return;
  const key = ev.key.toUpperCase();
  if (MOVEMENT_KEYS.has(key) && cameraCtrl.handleKeyUp(key)) {
    if (cameraCtrl.mode === 'camera_actions') {
      sendControlNow(performance.now());
    } else {
      lastControlSendMs = 0;
    }
  }
});

window.addEventListener('resize', () => {
  const w = window.innerWidth;
  const h = window.innerHeight;
  renderer.setSize(w, h);
  backgroundPass.setViewportSize(w, h);
  foregroundPass.setViewportSize(w, h);
});

const qualityParam = params.get('q');
if (qualityParam !== null && Number.isFinite(Number(qualityParam))) {
  wsClient.setOutputQuality(Number(qualityParam));
}

wsClient.connect(defaultWsUrl);

// Open the Titanfall Deployment + Protocol 2 Briefing overlay on startup while live /health & stream initialize
if (!params.get('preview_bg') && params.get('no_modal') !== '1') {
  hud.setMissionModalOpen(true);
}

function animate(nowMs: number): void {
  requestAnimationFrame(animate);
  const dtSec = Math.min((nowMs - lastTickMs) / 1000, 0.1);
  lastTickMs = nowMs;

  renderFrameCount += 1;
  if (nowMs - renderFpsTimerMs >= 500) {
    measuredRenderFps = Math.round((renderFrameCount * 1000) / (nowMs - renderFpsTimerMs));
    renderFrameCount = 0;
    renderFpsTimerMs = nowMs;
  }

  const paced = framePacer.step(nowMs, backgroundPass.texture);
  if (paced.swapped) {
    cameraCtrl.syncFromServerPoseIfNeeded(nowMs, paced.poseC2W);
    lightSampler.sampleIfDue(paced.bitmap, 4);
  }

  cameraCtrl.step(dtSec, nowMs);
  const motion = cameraCtrl.motionRates;
  const isMoving =
    cameraCtrl.hasActiveMotion ||
    Math.abs(motion.dyaw) > 0.01 ||
    Math.abs(motion.dpitch) > 0.01;
  if (isMoving && nowMs - lastControlSendMs >= 95) {
    lastControlSendMs = nowMs;
    sendControlNow(nowMs);
  }

  const scanElapsed = nowMs - scanPulseStartedMs;
  const liveScanPulse =
    scanElapsed >= 0 && scanElapsed <= SCAN_PULSE_DURATION_MS ? scanElapsed / SCAN_PULSE_DURATION_MS : 0.0;
  const scanPulse = demoPulseOverride !== null ? demoPulseOverride : liveScanPulse;

  const deltaR = cameraCtrl.computeResidualRotation(paced.ackEventId, paced.poseC2W, nowMs);
  const accentHex = activeFactionAccentHex();
  backgroundPass.update({
    deltaR,
    hasFrame: previewHasStaticFrame || framePacer.hasDisplayedFrame,
    collisionRisk: latestCollisionRisk,
    scanPulse,
    beaconProximity: latestBeaconProximity,
    beaconInRange: latestBeaconInRange,
    beaconAccentHex: accentHex,
    timeSec: nowMs / 1000,
  });

  if (foregroundPass.visible) {
    foregroundPass.update({
      dtSec,
      timeSec: nowMs / 1000,
      motion,
      collisionRisk: latestCollisionRisk,
      scanPulse,
      beaconProximity: latestBeaconProximity,
      beaconInRange: latestBeaconInRange,
      lights: lightSampler,
    });
  }

  // Pass 0: Render 3D point-cloud radar to offscreen WebGLRenderTarget before drawing cockpit
  radarPass.renderToTarget(renderer, dtSec);

  // Pass 1 (Neural BG + Homography + CAS) + Pass 2 (Depth-isolated Titanfall 2 PBR Cockpit)
  renderer.setRenderTarget(null);
  renderer.setViewport(0, 0, window.innerWidth, window.innerHeight);
  renderer.clear();
  renderer.render(backgroundPass.scene, backgroundPass.camera);
  if (foregroundPass.visible) {
    renderer.clearDepth();
    renderer.render(foregroundPass.scene, foregroundPass.camera);
  }

  const linkTel = wsClient.getLinkTelemetry(nowMs);
  hud.updateTick({
    nowMs,
    renderFps: measuredRenderFps,
    neuralFps: framePacer.neuralFps,
    chunkGenMs: framePacer.chunkGenMs,
    bufferDepth: framePacer.bufferDepth,
    bufferCap: framePacer.capacity,
    ackEventId: paced.ackEventId,
    ackRttMs: cameraCtrl.ackRttMs,
    wsLinkRttMs: linkTel.wsLinkRttMs,
    wsPingStallMs: linkTel.wsPingStallMs,
    httpProbeRttMs: linkTel.httpProbeRttMs,
    frameGapMs: linkTel.frameGapMs,
    maxFrameGapMs: linkTel.maxFrameGapMs,
    streamMbps: linkTel.streamMbps,
    avgFrameKb: linkTel.avgFrameKb,
    serverDroppedFrames: linkTel.serverDroppedFrames,
    calibratingRemainSec: cameraCtrl.calibrationRemainingSeconds(nowMs),
    activeKeys: cameraCtrl.activeKeys,
    yawRad: cameraCtrl.yaw,
    pitchRad: cameraCtrl.pitch,
    moveMag: Math.hypot(motion.forward, motion.strafe),
    lookRateX: motion.dyaw,
    lookRateY: motion.dpitch,
    pulseActive: nowMs < pulseKeyFlashUntilMs,
    modelLabel: foregroundPass.loadedLabel,
  });
}

requestAnimationFrame(animate);
