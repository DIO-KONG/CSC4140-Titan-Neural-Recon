import * as THREE from 'three';
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import type { CockpitVariant, LightingMode } from '../protocol.ts';
import type { BackgroundLightSampler } from './light_sampler.ts';
import { RADAR_APEX_V, RADAR_ASPECT, RADAR_FAN_RADIUS_V } from './radar_pass.ts';

/**
 * Camera-Space 3D Titanfall 2 Mech Cockpit Foreground Pass (`vFOV = 58.7 deg`).
 *
 * CG Architecture & Mathematical Rationale:
 * - Rendered strictly in camera-local space after `renderer.clearDepth()`, cleanly bypassing
 *   `LingBot-World`'s lack of per-frame Z-buffer and Action-Geometry Slip.
 * - Supports asynchronous loading of Draco-compressed glTF 2.0 `.glb` Titanfall 2 cockpits:
 *     1. `vanguard`  (`/models/titan_cockpit_vanguard.glb`  — BT-7274 open panoramic recon),
 *     2. `imc_heavy` (`/models/titan_cockpit_imc_heavy.glb` — IMC heavy armored canopy),
 *     3. `procedural` (lightweight built-in GLSL fallback — zero black frames during initial fetch).
 * - Runtime PBR Lighting Rig supports 3 live comparison modes (`[L]`):
 *     * `hybrid`  (default): 16x9 real-time background Hemisphere + Directional key-light coupling
 *                            combined with subtle built-in cockpit interior fill fallback;
 *     * `coupled`: pure background white-balance & directional key-light coupling;
 *     * `builtin`: fixed cockpit interior lighting (ablation control).
 *   Paired with a `PMREMGenerator` `RoomEnvironment` IBL map so brushed metallic titanium surfaces
 *   exhibit crisp physically-based specular highlights instead of going dark.
 * - Two-timescale diegetic latency masking:
 *     * Right-hand `Joystick_Pivot` (`k = 22 s^-1`, tau ~= 45 ms) & left-hand `Throttle_Pivot`
 *       (`k = 18 s^-1`) react immediately to player input;
 *     * Heavy mech chassis `root` (`k = 4.2 s^-1`, tau ~= 240 ms) follows with hydraulic lag
 *       to naturally absorb 1.0–1.5 s causal world-model latency.
 * - Center-console `Radar_Screen_Mount` plane binds `RadarPass`'s offscreen `WebGLRenderTarget`
 *   through a custom circular/fan tactical radar GLSL shader with scan-pulse & collision red rim.
 */

export const COCKPIT_MODEL_URLS: Record<Exclude<CockpitVariant, 'procedural'>, string> = {
  vanguard: '/models/titan_cockpit_vanguard.glb',
  imc_heavy: '/models/titan_cockpit_imc_heavy.glb',
};

interface BoundGlbRig {
  group: THREE.Group;
  joystickPivot: THREE.Object3D | null;
  joystickBaseRot: THREE.Euler;
  throttlePivot: THREE.Object3D | null;
  throttleBaseRot: THREE.Euler;
  statusMaterials: THREE.MeshStandardMaterial[];
}

export class CockpitForegroundPass {
  public readonly scene = new THREE.Scene();
  public readonly camera: THREE.PerspectiveCamera;
  public readonly root = new THREE.Group();
  public visible = true;
  public lightingMode: LightingMode = 'hybrid';
  public activeVariant: CockpitVariant = 'vanguard';
  public customModelUrl: string | null = null;
  public loadedLabel = 'procedural (loading GLB...)';

  private readonly proceduralGroup = new THREE.Group();
  private readonly glbHolder = new THREE.Group();
  private readonly glbCache = new Map<string, BoundGlbRig>();
  private activeRig: BoundGlbRig | null = null;
  private loadGeneration = 0;

  private readonly gltfLoader: GLTFLoader;
  private readonly dracoLoader: DRACOLoader;
  private readonly maxAnisotropy: number;

  // PBR lights for loaded Titanfall 2 `.glb` cockpits
  private readonly coupledHemi = new THREE.HemisphereLight(0x8bb4e8, 0x3b3344, 1.35);
  private readonly coupledKey = new THREE.DirectionalLight(0xfff1dc, 2.2);
  private readonly builtinFill = new THREE.PointLight(0x52b6ff, 1.15, 6.0, 1.4);
  private readonly builtinRim = new THREE.DirectionalLight(0x88c4ff, 0.75);
  private readonly alertLight = new THREE.PointLight(0xff2211, 0.0, 4.5, 1.5);

  // Fallback procedural shader materials + shared embedded Radar screen GLSL material
  private readonly armorMat: THREE.ShaderMaterial;
  private readonly darkTrimMat: THREE.ShaderMaterial;
  private readonly statusMat: THREE.ShaderMaterial;
  private readonly radarScreenMat: THREE.ShaderMaterial;
  private readonly fallbackStickPivot = new THREE.Group();

  private swayPos = new THREE.Vector3();
  private swayRot = new THREE.Vector3();
  private readonly tmpChassisPos = new THREE.Vector3();
  private readonly tmpChassisRot = new THREE.Vector3();
  private readonly tmpAlertColor = new THREE.Color();
  private readonly safeLedColor = new THREE.Color(0x22e8f5);
  private readonly warnLedColor = new THREE.Color(0xffa61a);
  private readonly dangerLedColor = new THREE.Color(0xff221c);

  private stickTilt = new THREE.Vector2();
  private throttleTilt = 0;
  private bobPhase = 0;

  constructor(viewWidth: number, viewHeight: number, renderer?: THREE.WebGLRenderer) {
    this.camera = new THREE.PerspectiveCamera(58.7, viewWidth / Math.max(1, viewHeight), 0.04, 20.0);

    // Offline Draco + glTF 2.0 loader
    this.dracoLoader = new DRACOLoader();
    this.dracoLoader.setDecoderPath('/draco/');
    this.gltfLoader = new GLTFLoader();
    this.gltfLoader.setDRACOLoader(this.dracoLoader);

    // Studio IBL environment so high-metallic titanium surfaces catch crisp specular reflections
    this.maxAnisotropy = renderer ? Math.min(8, renderer.capabilities.getMaxAnisotropy()) : 4;
    if (renderer) {
      const pmrem = new THREE.PMREMGenerator(renderer);
      const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
      this.scene.environment = envTex;
      this.scene.environmentIntensity = 0.68;
      pmrem.dispose();
    }

    // Lighting rig in camera space (+X right, +Y up, -Z forward)
    this.coupledKey.position.set(0.7, 1.4, 1.0);
    this.builtinFill.position.set(0.0, 0.18, -0.35);
    this.builtinRim.position.set(-0.6, 0.9, 0.8);
    this.alertLight.position.set(0.0, -0.15, -0.55);
    this.scene.add(this.coupledHemi, this.coupledKey, this.builtinFill, this.builtinRim, this.alertLight);

    const makeArmorShader = (baseRgb: [number, number, number], roughness: number, f0: number) =>
      new THREE.ShaderMaterial({
        uniforms: {
          uBaseColor: { value: new THREE.Color(...baseRgb) },
          uSkyColor: { value: new THREE.Color(0.52, 0.65, 0.85) },
          uGroundColor: { value: new THREE.Color(0.24, 0.22, 0.28) },
          uKeyColor: { value: new THREE.Color(0.95, 0.92, 0.88) },
          uKeyDir: { value: new THREE.Vector3(0.35, 0.72, 0.55).normalize() },
          uFillColor: { value: new THREE.Color(0.16, 0.22, 0.32) },
          uFillIntensity: { value: 0.28 },
          uRoughness: { value: roughness },
          uFresnelF0: { value: f0 },
          uCollisionRisk: { value: 0.0 },
        },
        vertexShader: /* glsl */ `
          varying vec3 vNormalView;
          varying vec3 vViewPos;
          void main() {
            vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
            vViewPos = -mvPos.xyz;
            vNormalView = normalize(normalMatrix * normal);
            gl_Position = projectionMatrix * mvPos;
          }
        `,
        fragmentShader: /* glsl */ `
          uniform vec3 uBaseColor;
          uniform vec3 uSkyColor;
          uniform vec3 uGroundColor;
          uniform vec3 uKeyColor;
          uniform vec3 uKeyDir;
          uniform vec3 uFillColor;
          uniform float uFillIntensity;
          uniform float uRoughness;
          uniform float uFresnelF0;
          uniform float uCollisionRisk;
          varying vec3 vNormalView;
          varying vec3 vViewPos;

          void main() {
            vec3 N = normalize(vNormalView);
            vec3 V = normalize(vViewPos);
            vec3 L = normalize(uKeyDir);
            vec3 H = normalize(L + V);
            float hemiT = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
            vec3 ambient = mix(uGroundColor, uSkyColor, hemiT) * uBaseColor * 0.65;
            vec3 fill = uFillColor * uBaseColor * uFillIntensity;
            float ndotl = max(dot(N, L), 0.0);
            vec3 diffuse = uBaseColor * uKeyColor * ndotl * 0.72;
            float shininess = mix(96.0, 16.0, clamp(uRoughness, 0.0, 1.0));
            float specPow = pow(max(dot(N, H), 0.0), shininess);
            vec3 specular = uKeyColor * specPow * mix(0.45, 0.12, uRoughness);
            float fresnel = uFresnelF0 + (1.0 - uFresnelF0) * pow(1.0 - max(dot(N, V), 0.0), 4.0);
            vec3 alertTint = vec3(1.0, 0.18, 0.08) * clamp(uCollisionRisk, 0.0, 1.0) * 0.55;
            vec3 rim = (uSkyColor * 0.35 + alertTint) * fresnel;
            vec3 finalCol = ambient + fill + diffuse + specular + rim;
            gl_FragColor = vec4(pow(max(finalCol, 0.0), vec3(1.0 / 2.2)), 1.0);
          }
        `,
      });

    this.armorMat = makeArmorShader([0.16, 0.19, 0.23], 0.38, 0.12);
    this.darkTrimMat = makeArmorShader([0.07, 0.08, 0.10], 0.58, 0.08);

    this.statusMat = new THREE.ShaderMaterial({
      uniforms: {
        uCollisionRisk: { value: 0.0 },
        uTime: { value: 0.0 },
      },
      vertexShader: `void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: /* glsl */ `
        uniform float uCollisionRisk;
        uniform float uTime;
        void main() {
          vec3 safe = vec3(0.12, 0.90, 0.95);
          vec3 warn = vec3(1.0, 0.65, 0.10);
          vec3 danger = vec3(1.0, 0.14, 0.12);
          float r = clamp(uCollisionRisk, 0.0, 1.0);
          vec3 c = r < 0.5 ? mix(safe, warn, r * 2.0) : mix(warn, danger, (r - 0.5) * 2.0);
          float pulse = r > 0.5 ? (0.7 + 0.3 * sin(uTime * 12.0)) : 1.0;
          gl_FragColor = vec4(c * pulse, 1.0);
        }
      `,
    });

    // Frameless Titanfall 2 Forward-Sector 112-deg Holographic LIDAR Fan (`Radar_Screen_Mount`)
    // Apex anchored at bottom-center (0.5, RADAR_APEX_V) directly over the physical Radar_Emitter_Pod.
    this.radarScreenMat = new THREE.ShaderMaterial({
      side: THREE.DoubleSide,
      transparent: true,
      depthWrite: false,
      uniforms: {
        uRadarTex: { value: null as THREE.Texture | null },
        uHasRadar: { value: 0.0 },
        uCollisionRisk: { value: 0.0 },
        uScanPulse: { value: 0.0 },
        uFlipRadarY: { value: 1.0 },
        uAspect: { value: RADAR_ASPECT },
        uApexV: { value: RADAR_APEX_V },
        uFanRadius: { value: RADAR_FAN_RADIUS_V },
        uFactionPrimary: { value: new THREE.Color(0x22e3f2) },
        uFactionAccent: { value: new THREE.Color(0xff9d1c) },
        uTime: { value: 0.0 },
      },
      vertexShader: /* glsl */ `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform sampler2D uRadarTex;
        uniform float uHasRadar;
        uniform float uCollisionRisk;
        uniform float uScanPulse;
        uniform float uFlipRadarY;
        uniform float uAspect;
        uniform float uApexV;
        uniform float uFanRadius;
        uniform vec3 uFactionPrimary;
        uniform vec3 uFactionAccent;
        uniform float uTime;
        varying vec2 vUv;

        void main() {
          // glTF 2.0 meshes have UV v=0 at top whereas WebGLRenderTarget has v=1 at top;
          // flipping V aligns forward (-Z Three.js / +Z OpenCV) strictly UP toward the windshield.
          vec2 radarUv = vec2(vUv.x, mix(vUv.y, 1.0 - vUv.y, uFlipRadarY));

          // Isometric polar coordinates centered at the bottom emitter apex (0.5, uApexV)
          vec2 q = vec2((radarUv.x - 0.5) * uAspect, radarUv.y - uApexV);
          float dist = length(q);
          float rNorm = dist / uFanRadius;
          float ang = atan(q.x, q.y); // 0 = straight up, +right, -left
          float absAng = abs(ang);

          // 112-deg forward tactical sector (+-56 deg = +-0.9774 rad) + small emitter hub around apex
          const float HALF_FAN = 0.97738;
          const float FOV_HALF = 0.78540; // +-45 deg active camera frustum
          float angMargin = absAng - HALF_FAN;
          // Convert angular excess into physical UV distance so side rail anti-aliasing is uniform
          float sideDist = max(angMargin, 0.0) * max(dist, 0.08);
          float radialExcess = rNorm - 1.0;

          // Smooth fan aperture mask (including compact circular emitter hub rNorm <= 0.068 at apex)
          float fanMask = (1.0 - smoothstep(-0.008, 0.014, radialExcess))
                        * (1.0 - smoothstep(0.0, 0.014, sideDist));
          float hubMask = 1.0 - smoothstep(0.052, 0.072, rNorm);
          float aperture = max(fanMask, hubMask);
          if (aperture < 0.004) {
            discard;
          }

          float danger = clamp(uCollisionRisk, 0.0, 1.0);
          vec3 hudCol = mix(uFactionPrimary, vec3(1.0, 0.22, 0.14), danger * 0.85);
          vec3 base = mix(vec3(0.008, 0.036, 0.062), vec3(0.14, 0.018, 0.024), danger * 0.75);
          vec3 col = base;
          float pointBoost = 0.0;

          if (uHasRadar > 0.5) {
            vec3 tex = texture2D(uRadarTex, radarUv).rgb;
            pointBoost = clamp(max(tex.r, max(tex.g, tex.b)) * 1.4, 0.0, 1.0);
            col = mix(base, tex, 0.92);
          }

          // Concentric sector range arcs (33%, 66%, 100%) strictly inside the 112-deg fan
          float inFan = step(absAng, HALF_FAN + 0.018) * step(0.065, rNorm);
          float arc1 = (1.0 - smoothstep(0.005, 0.015, abs(rNorm - 0.33))) * inFan;
          float arc2 = (1.0 - smoothstep(0.005, 0.015, abs(rNorm - 0.66))) * inFan;
          float outerArc = (1.0 - smoothstep(0.006, 0.022, abs(rNorm - 0.985))) * inFan;

          // Side boundary rails (+-56 deg) + subtle inner camera FOV rails (+-45 deg) + 0-deg boresight
          float sideEdgePx = abs(absAng - HALF_FAN) * max(dist, 0.06);
          float sideRail = (1.0 - smoothstep(0.004, 0.013, sideEdgePx)) * step(0.05, rNorm) * step(rNorm, 1.005);

          float fovEdgePx = abs(absAng - FOV_HALF) * max(dist, 0.06);
          float fovDash = smoothstep(0.25, 0.55, sin(rNorm * 46.0));
          float fovRail = (1.0 - smoothstep(0.003, 0.010, fovEdgePx)) * step(0.12, rNorm) * step(rNorm, 0.97) * (0.35 + 0.65 * fovDash);

          float centerPx = abs(q.x);
          float centerTick = smoothstep(0.35, 0.65, sin(rNorm * 38.0));
          float boresight = (1.0 - smoothstep(0.0025, 0.008, centerPx)) * step(0.10, rNorm) * step(rNorm, 0.97) * centerTick * 0.55;

          // Outer rim degree ticks every 15 deg (-45..+45 deg) with highlighted 0-deg center notch
          const float TICK_STEP = 0.26180; // 15 deg
          float tickMod = abs(mod(ang + 0.5 * TICK_STEP, TICK_STEP) - 0.5 * TICK_STEP) * max(dist, 0.1);
          float rimTicks = (1.0 - smoothstep(0.003, 0.010, tickMod)) * smoothstep(0.91, 0.93, rNorm) * step(rNorm, 0.995) * inFan;
          float centerNotch = (1.0 - smoothstep(0.006, 0.015, abs(q.x))) * smoothstep(0.89, 0.92, rNorm) * step(rNorm, 1.005);

          float gridLine = max(max(arc1 * 0.65, arc2 * 0.72), max(fovRail * 0.48, max(boresight, rimTicks * 0.85)));
          float borderGlow = max(outerArc, sideRail);
          col += hudCol * gridLine * 0.58;
          col += hudCol * borderGlow * (0.95 + 0.40 * danger);
          col += mix(uFactionAccent, vec3(1.0, 0.25, 0.15), danger) * centerNotch * 0.95;

          // Emitter hub core glow tying the floating fan visually to Radar_Emitter_Pod
          float hubRing = (1.0 - smoothstep(0.005, 0.015, abs(rNorm - 0.056))) * hubMask;
          float hubCore = (1.0 - smoothstep(0.0, 0.042, rNorm)) * 0.45;
          col += hudCol * (hubRing * 0.9 + hubCore);

          // Ping-pong Titanfall LIDAR sweep beam scanning smoothly across +-54 deg
          float sweepAng = sin(uTime * 1.45) * 0.94;
          float sweepVelSign = cos(uTime * 1.45) >= 0.0 ? 1.0 : -1.0;
          float dSweep = (ang - sweepAng) * sweepVelSign;
          float beamLead = exp(-abs(ang - sweepAng) * 26.0);
          float beamTrail = smoothstep(-0.42, 0.0, dSweep) * (1.0 - smoothstep(0.0, 0.03, dSweep)) * 0.42;
          float sweepGlow = (beamLead * 0.55 + beamTrail) * inFan * smoothstep(0.06, 0.22, rNorm) * (1.0 - smoothstep(0.92, 1.0, rNorm));
          col += hudCol * sweepGlow * 0.42;

          // Active [SPACE] Sonar Pulse expanding cleanly as an arc strictly inside the fan
          float pulseBand = 0.0;
          if (uScanPulse > 0.005 && uScanPulse < 0.995) {
            pulseBand = (1.0 - smoothstep(0.018, 0.075, abs(rNorm - uScanPulse))) * (1.0 - uScanPulse) * inFan;
            col += mix(vec3(0.28, 0.98, 1.0), uFactionAccent, 0.25) * pulseBand * 1.1;
          }

          // Danger perimeter wash along the outer arc
          col = mix(col, vec3(1.0, 0.18, 0.10), smoothstep(0.78, 0.99, rNorm) * danger * 0.62 * inFan);

          // Subtle holographic scanlines + crisp aperture feathering
          float scanline = 0.92 + 0.08 * sin(radarUv.y * 185.0);
          float alpha = clamp(
            0.56 + 0.24 * gridLine + 0.34 * borderGlow + 0.30 * pointBoost + 0.28 * pulseBand + 0.22 * hubRing,
            0.0,
            0.96
          ) * aperture;
          gl_FragColor = vec4(col * scanline, alpha);
        }
      `,
    });

    this.buildProceduralFallback();
    this.root.add(this.proceduralGroup);
    this.root.add(this.glbHolder);
    this.scene.add(this.root);
  }

  private buildProceduralFallback(): void {
    for (const side of [-1, 1]) {
      const pillar = new THREE.Mesh(new THREE.BoxGeometry(0.14, 1.75, 0.20), this.armorMat);
      pillar.position.set(side * 1.12, -0.02, -1.28);
      pillar.rotation.z = side * -0.14;
      pillar.rotation.y = side * -0.32;
      this.proceduralGroup.add(pillar);
    }
    const brow = new THREE.Mesh(new THREE.BoxGeometry(2.15, 0.12, 0.24), this.armorMat);
    brow.position.set(0, 0.72, -1.28);
    brow.rotation.x = 0.22;
    this.proceduralGroup.add(brow);

    const lowerDash = new THREE.Mesh(new THREE.BoxGeometry(1.45, 0.18, 0.32), this.armorMat);
    lowerDash.position.set(0, -0.66, -1.18);
    lowerDash.rotation.x = -0.35;
    this.proceduralGroup.add(lowerDash);

    const screen = new THREE.Mesh(
      new THREE.PlaneGeometry(0.24 * RADAR_ASPECT, 0.24),
      this.radarScreenMat
    );
    screen.position.set(0, -0.42, -0.995);
    screen.rotation.x = -0.28;
    this.proceduralGroup.add(screen);

    this.fallbackStickPivot.position.set(0.34, -0.44, -0.95);
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.020, 0.18, 12), this.armorMat);
    shaft.position.y = 0.09;
    this.fallbackStickPivot.add(shaft);
    const grip = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.07, 0.06), this.statusMat);
    grip.position.y = 0.21;
    this.fallbackStickPivot.add(grip);
    this.proceduralGroup.add(this.fallbackStickPivot);
  }

  public async loadVariant(variant: CockpitVariant, customUrl?: string): Promise<void> {
    this.activeVariant = variant;
    this.customModelUrl = customUrl || null;
    this.loadGeneration += 1;
    const gen = this.loadGeneration;

    if (variant === 'procedural') {
      this.glbHolder.clear();
      this.activeRig = null;
      this.proceduralGroup.visible = true;
      this.loadedLabel = 'Procedural Fallback';
      return;
    }

    const url = customUrl || COCKPIT_MODEL_URLS[variant];
    const cached = this.glbCache.get(url);
    if (cached) {
      this.activateRig(cached, variant, url);
      return;
    }

    this.loadedLabel = `Loading ${variant}...`;
    try {
      const gltf = await this.gltfLoader.loadAsync(url);
      if (gen !== this.loadGeneration) return;
      const rig = this.bindGlbScene(gltf.scene);
      this.glbCache.set(url, rig);
      this.activateRig(rig, variant, url);
    } catch (err) {
      console.error(`[CockpitForegroundPass] Failed to load GLB ${url}:`, err);
      if (gen !== this.loadGeneration) return;
      this.glbHolder.clear();
      this.activeRig = null;
      this.proceduralGroup.visible = true;
      this.loadedLabel = `Fallback (GLB load error)`;
    }
  }

  private bindGlbScene(sceneRoot: THREE.Group): BoundGlbRig {
    let joystickPivot: THREE.Object3D | null = null;
    let throttlePivot: THREE.Object3D | null = null;
    const statusMaterials: THREE.MeshStandardMaterial[] = [];

    sceneRoot.traverse((obj) => {
      const name = obj.name || '';
      if (name === 'Joystick_Pivot' || name === 'Joystick' || name.toLowerCase() === 'joystick') {
        joystickPivot = obj;
      } else if (name === 'Throttle_Pivot' || name.toLowerCase().includes('throttle_pivot')) {
        throttlePivot = obj;
      }

      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        mesh.frustumCulled = false;

        // Bind live 3D RadarPass fan shader directly onto the frameless GLB radar screen plane
        // and widen X to match RADAR_ASPECT (1.44) so the 112-deg forward LIDAR fan fits cleanly
        if (name === 'Radar_Screen_Mount' || name.toLowerCase().includes('radar_screen_mount')) {
          mesh.material = this.radarScreenMat;
          mesh.scale.set(RADAR_ASPECT, 1.0, 1.0);
          return;
        }

        // Collect emissive status LED materials and tune authentic TF2 holo-screen monitors
        const isStatus =
          name.startsWith('Status_Bar') ||
          name.includes('Stick_Hat') ||
          name.includes('Throttle_LED') ||
          (obj.parent && obj.parent.name === 'Status_LEDs');

        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        for (const m of mats) {
          if (m && (m as THREE.MeshStandardMaterial).isMeshStandardMaterial) {
            const std = m as THREE.MeshStandardMaterial;
            std.envMapIntensity = 0.92;
            // Enable 8x anisotropic filtering on authentic Respawn cockpit maps so oblique stencils stay razor-sharp
            for (const tex of [std.map, std.emissiveMap, std.normalMap, std.roughnessMap, std.metalnessMap]) {
              if (tex) {
                tex.anisotropy = this.maxAnisotropy;
                tex.needsUpdate = true;
              }
            }
            if (std.emissiveMap && !std.map) {
              // Dedicated emissive-only display mesh (legacy/custom GLB): prevent ACES ambient washout
              std.color.setRGB(0.05, 0.07, 0.09);
              std.roughness = 0.32;
              std.metalness = 0.05;
              std.emissiveIntensity = 0.75;
            } else if (std.emissiveMap && std.map) {
              // Authentic Respawn composite PBR atlas (albedo + backlit displays): preserve full baseColor!
              std.emissiveIntensity = 1.25;
            }
            if (isStatus && !statusMaterials.includes(std)) {
              statusMaterials.push(std);
            }
          }
        }
      }
    });

    const jsObj = joystickPivot as THREE.Object3D | null;
    const thObj = throttlePivot as THREE.Object3D | null;
    return {
      group: sceneRoot,
      joystickPivot: jsObj,
      joystickBaseRot: jsObj ? jsObj.rotation.clone() : new THREE.Euler(),
      throttlePivot: thObj,
      throttleBaseRot: thObj ? thObj.rotation.clone() : new THREE.Euler(),
      statusMaterials,
    };
  }

  private activateRig(rig: BoundGlbRig, variant: CockpitVariant, url: string): void {
    this.glbHolder.clear();
    this.glbHolder.add(rig.group);
    this.activeRig = rig;
    this.proceduralGroup.visible = false;
    this.loadedLabel =
      variant === 'vanguard'
        ? 'TF2 Vanguard (BT-7274)'
        : variant === 'imc_heavy'
          ? 'TF2 IMC Cold-Steel Titan'
          : url.split('/').pop() || 'Custom GLB';
  }

  public cycleVariant(): CockpitVariant {
    const order: CockpitVariant[] = ['vanguard', 'imc_heavy', 'procedural'];
    const next = order[(order.indexOf(this.activeVariant) + 1) % order.length];
    void this.loadVariant(next);
    return next;
  }

  public cycleLightingMode(): LightingMode {
    const order: LightingMode[] = ['hybrid', 'coupled', 'builtin'];
    this.lightingMode = order[(order.indexOf(this.lightingMode) + 1) % order.length];
    return this.lightingMode;
  }

  public setRadarTexture(texture: THREE.Texture | null): void {
    this.radarScreenMat.uniforms.uRadarTex.value = texture;
    this.radarScreenMat.uniforms.uHasRadar.value = texture ? 1.0 : 0.0;
  }

  public setViewportSize(width: number, height: number): void {
    this.camera.aspect = width / Math.max(1, height);
    this.camera.updateProjectionMatrix();
  }

  public update(params: {
    dtSec: number;
    timeSec: number;
    motion: { forward: number; strafe: number; dyaw: number; dpitch: number };
    collisionRisk: number;
    scanPulse: number;
    beaconProximity?: number;
    beaconInRange?: boolean;
    lights: BackgroundLightSampler;
  }): void {
    const dt = Math.min(Math.max(params.dtSec, 0), 0.1);
    const moveMag = Math.min(1.0, Math.hypot(params.motion.forward, params.motion.strafe));
    this.bobPhase += dt * (2.2 + moveMag * 7.2);

    // Heavy mech chassis: slower hydraulic lag behind immediate pilot controls
    this.tmpChassisPos.set(
      -params.motion.strafe * 0.015 + Math.sin(this.bobPhase * 0.5) * 0.0025 * moveMag,
      Math.abs(Math.cos(this.bobPhase)) * -0.008 * moveMag - 0.0018 * Math.sin(params.timeSec * 1.8),
      params.motion.forward * 0.009
    );
    this.tmpChassisRot.set(
      THREE.MathUtils.clamp(-params.motion.dpitch * 0.024, -0.028, 0.028),
      THREE.MathUtils.clamp(-params.motion.dyaw * 0.032, -0.036, 0.036),
      -params.motion.strafe * 0.018
    );
    const chassisAlpha = 1.0 - Math.exp(-4.2 * dt);
    this.swayPos.lerp(this.tmpChassisPos, chassisAlpha);
    this.swayRot.lerp(this.tmpChassisRot, chassisAlpha);
    this.root.position.copy(this.swayPos);
    this.root.rotation.set(this.swayRot.x, this.swayRot.y, this.swayRot.z);

    // Instant pilot control stick & throttle response (masks 1.0-1.5s causal world latency)
    const stickTargetX = THREE.MathUtils.clamp(
      params.motion.strafe * 0.34 + params.motion.dyaw * 0.36,
      -0.42,
      0.42
    );
    const stickTargetY = THREE.MathUtils.clamp(
      params.motion.forward * 0.28 - params.motion.dpitch * 0.28,
      -0.32,
      0.32
    );
    const stickAlpha = 1.0 - Math.exp(-22.0 * dt);
    this.stickTilt.x = THREE.MathUtils.lerp(this.stickTilt.x, stickTargetX, stickAlpha);
    this.stickTilt.y = THREE.MathUtils.lerp(this.stickTilt.y, stickTargetY, stickAlpha);

    const throttleTarget = THREE.MathUtils.clamp(params.motion.forward * 0.36, -0.34, 0.38);
    const throttleAlpha = 1.0 - Math.exp(-18.0 * dt);
    this.throttleTilt = THREE.MathUtils.lerp(this.throttleTilt, throttleTarget, throttleAlpha);

    if (this.activeRig) {
      if (this.activeRig.joystickPivot) {
        this.activeRig.joystickPivot.rotation.set(
          this.activeRig.joystickBaseRot.x - this.stickTilt.y,
          this.activeRig.joystickBaseRot.y,
          this.activeRig.joystickBaseRot.z - this.stickTilt.x
        );
      }
      if (this.activeRig.throttlePivot) {
        this.activeRig.throttlePivot.rotation.set(
          this.activeRig.throttleBaseRot.x - this.throttleTilt,
          this.activeRig.throttleBaseRot.y,
          this.activeRig.throttleBaseRot.z
        );
      }
    } else {
      this.fallbackStickPivot.rotation.z = -this.stickTilt.x;
      this.fallbackStickPivot.rotation.x = -this.stickTilt.y;
    }

    // Update PBR lighting rig according to active lightingMode (`hybrid` / `coupled` / `builtin`)
    const useCoupled = this.lightingMode === 'hybrid' || this.lightingMode === 'coupled';
    const useBuiltin = this.lightingMode === 'hybrid' || this.lightingMode === 'builtin';

    this.coupledHemi.color.copy(params.lights.skyColor);
    this.coupledHemi.groundColor.copy(params.lights.groundColor);
    this.coupledHemi.intensity = useCoupled ? (this.lightingMode === 'coupled' ? 2.25 : 1.65) : 0.0;

    this.coupledKey.color.copy(params.lights.keyColor);
    this.coupledKey.position.copy(params.lights.keyDir).multiplyScalar(2.4);
    this.coupledKey.intensity = useCoupled ? (this.lightingMode === 'coupled' ? 3.4 : 2.5) : 0.0;

    this.builtinFill.intensity = useBuiltin ? (this.lightingMode === 'builtin' ? 2.6 : 1.15) : 0.0;
    this.builtinRim.intensity = useBuiltin ? (this.lightingMode === 'builtin' ? 1.75 : 0.62) : 0.0;
    this.scene.environmentIntensity =
      this.lightingMode === 'coupled' ? 0.42 : this.lightingMode === 'builtin' ? 0.78 : 0.68;

    // Collision alert red interior bounce & diegetic LED strips
    const risk = THREE.MathUtils.clamp(params.collisionRisk, 0.0, 1.0);
    const pulse = risk > 0.5 ? 0.65 + 0.35 * Math.sin(params.timeSec * 12.0) : 1.0;
    this.alertLight.intensity = risk > 0.35 ? (risk - 0.35) * 4.5 * pulse : 0.0;

    if (risk < 0.5) {
      this.tmpAlertColor.copy(this.safeLedColor).lerp(this.warnLedColor, risk * 2.0);
    } else {
      this.tmpAlertColor.copy(this.warnLedColor).lerp(this.dangerLedColor, (risk - 0.5) * 2.0);
    }
    const bProx = THREE.MathUtils.clamp(params.beaconProximity ?? 0.0, 0.0, 1.0);
    const bInRange = Boolean(params.beaconInRange);
    let ledPulse = pulse;
    if (risk < 0.35 && bProx > 0.05) {
      const targetAccent = this.activeVariant === 'imc_heavy' ? this.safeLedColor : this.warnLedColor;
      this.tmpAlertColor.lerp(targetAccent, bInRange ? 0.92 : bProx * 0.72);
      const bWave = bInRange
        ? 0.9 + 0.35 * Math.sin(params.timeSec * 8.0)
        : 0.75 + 0.25 * Math.sin(params.timeSec * (2.5 + 8.0 * bProx));
      ledPulse = Math.max(pulse, bWave);
    }
    if (this.activeRig) {
      for (const m of this.activeRig.statusMaterials) {
        m.emissive.copy(this.tmpAlertColor);
        m.emissiveIntensity = (0.85 + risk * 1.35 + (bInRange ? 0.45 : bProx * 0.25)) * ledPulse;
      }
    }

    // Update fallback shader uniforms & embedded radar screen uniforms
    const fallbackFill = useBuiltin ? (this.lightingMode === 'builtin' ? 0.85 : 0.28) : 0.0;
    for (const mat of [this.armorMat, this.darkTrimMat]) {
      mat.uniforms.uSkyColor.value.copy(useCoupled ? params.lights.skyColor : this.safeLedColor);
      mat.uniforms.uGroundColor.value.copy(useCoupled ? params.lights.groundColor : this.darkTrimMat.uniforms.uBaseColor.value);
      mat.uniforms.uKeyColor.value.copy(useCoupled ? params.lights.keyColor : new THREE.Color(0.85, 0.92, 1.0));
      mat.uniforms.uKeyDir.value.copy(params.lights.keyDir);
      mat.uniforms.uFillIntensity.value = fallbackFill;
      mat.uniforms.uCollisionRisk.value = risk;
    }

    this.statusMat.uniforms.uCollisionRisk.value = risk;
    this.statusMat.uniforms.uTime.value = params.timeSec;
    this.radarScreenMat.uniforms.uCollisionRisk.value = risk;
    this.radarScreenMat.uniforms.uScanPulse.value = params.scanPulse;
    this.radarScreenMat.uniforms.uFlipRadarY.value = this.activeRig ? 1.0 : 0.0;
    if (this.activeVariant === 'imc_heavy') {
      (this.radarScreenMat.uniforms.uFactionPrimary.value as THREE.Color).setHex(0x38d6ff);
      (this.radarScreenMat.uniforms.uFactionAccent.value as THREE.Color).setHex(0x9be7ff);
    } else {
      (this.radarScreenMat.uniforms.uFactionPrimary.value as THREE.Color).setHex(0x22e3f2);
      (this.radarScreenMat.uniforms.uFactionAccent.value as THREE.Color).setHex(0xff9d1c);
    }
    this.radarScreenMat.uniforms.uTime.value = params.timeSec;
  }
}
