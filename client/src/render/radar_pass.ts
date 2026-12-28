import * as THREE from 'three';
import type { MapUpdateMsg } from '../protocol.ts';

/**
 * Independent 3D Point-Cloud Radar rendered to an offscreen WebGLRenderTarget
 * and consumed by the cockpit center-console circular radar screen (`LingBot-Map 2.0`).
 *
 * Coordinate Conversion & Mathematical Derivation:
 * - Backend `map_update` reports points & `pose_map_c2w` in OpenCV world coordinates:
 *     +X = right, +Y = down, +Z = forward (optical axis).
 * - Three.js uses right-handed OpenGL world coordinates:
 *     +X = right, +Y = up, -Z = forward.
 * - Basis-change similarity matrix B = diag(1, -1, -1, 1) (where det(B_3) = +1, B^{-1} = B):
 *     p_gl = B_3 * p_cv = (x, -y, -z)
 *     T_gl = B * T_cv * B^{-1}
 *   Preserves handedness and maps OpenCV forward (+Z) to Three.js forward (-Z) and OpenCV up (-Y) to Three.js up (+Y).
 * - Heading-Up Radar Camera:
 *   The overhead radar camera sits directly above `playerPosGl` looking straight down along `-Y`
 *   with `camera.up` smoothly tracking the Titan's horizontal Three.js forward direction
 *   `f_gl_xz = normalize(pose_cv[0][2], 0, -pose_cv[2][2])`. Thus the top of the circular
 *   cockpit radar ALWAYS aligns with the windshield center (Heading-Up), matching the top compass
 *   bar 1:1 while the camera height & frustum scale adapt automatically between real `d_ref`-normalized
 *   G4 point clouds (`~0.5..1.5` radius) and offline mock worlds (`~4..6` radius).
 * - Custom circular point-sprite GLSL shader projects world point diameter `s` onto the `rtSize`
 *   offscreen target with perspective attenuation:
 *     gl_PointSize = clamp(uPointScale / max(-mvPos.z, 0.25), uMinPointPx, uMaxPointPx)
 *   where `uPointScale ~= s * rtSize / (2 * tan(vFOV / 2))`, and discards fragments outside the
 *   inscribed circle `|gl_PointCoord - 0.5|^2 > 0.25` with an anti-aliased radial edge.
 *
 * Important Three.js RenderTarget detail:
 * - Main canvas uses `pixelRatio > 1`. When rendering into a `WebGLRenderTarget`, do NOT call
 *   `renderer.setViewport(0, 0, rtSize, rtSize)`, because Three.js multiplies viewport by
 *   `pixelRatio` and overflows the RT's physical pixel bounds. Rely on `setRenderTarget(rt)` to
 *   bind the RT's physical viewport, then restore previous target, scissor state, and clear color.
 */
export class RadarPass {
  public readonly scene = new THREE.Scene();
  public readonly camera = new THREE.PerspectiveCamera(50, 1, 0.1, 120);

  private readonly rtSize = 256;
  private readonly renderTarget: THREE.WebGLRenderTarget;

  private readonly maxPoints = 4096;
  private readonly pointGeometry = new THREE.BufferGeometry();
  private readonly positions = new Float32Array(this.maxPoints * 3);
  private readonly colors = new Float32Array(this.maxPoints * 3);

  private readonly pointSpriteMat: THREE.ShaderMaterial;
  private readonly frustumLines: THREE.LineSegments;
  private readonly frustumPoseMat = new THREE.Matrix4();
  private readonly scaleMat = new THREE.Matrix4();
  private readonly ringGroup = new THREE.Group();
  private readonly trailMax = 96;
  private readonly trailPositions = new Float32Array(this.trailMax * 3);
  private readonly trailGeometry = new THREE.BufferGeometry();
  private trailCount = 0;

  // Active 3D spatial beacon rendered in the same LingBot-Map OpenCV -> OpenGL coordinate frame
  private readonly beaconGroup = new THREE.Group();
  private readonly beaconDiamond: THREE.Mesh;
  private readonly beaconDiamondMat: THREE.MeshBasicMaterial;
  private readonly beaconRing: THREE.Mesh;
  private readonly beaconRingMat: THREE.MeshBasicMaterial;
  private readonly beaconLine: THREE.Line;
  private readonly beaconLinePositions = new Float32Array(6);
  private readonly beaconLineMat: THREE.LineBasicMaterial;
  private readonly beaconPosGl = new THREE.Vector3();
  private hasActiveBeacon = false;
  private beaconProximity = 0.0;
  private beaconInRange = false;
  private beaconPulsePhase = 0.0;

  private readonly basis4 = new THREE.Matrix4().makeScale(1, -1, -1);
  private readonly tmpMat4 = new THREE.Matrix4();
  private readonly targetCamPos = new THREE.Vector3(0, 2.8, 0);
  private readonly targetUpGl = new THREE.Vector3(0, 0, -1);
  private readonly currentUpGl = new THREE.Vector3(0, 0, -1);
  private readonly playerPosGl = new THREE.Vector3(0, 0, 0);
  private adaptiveHalfSpan = 1.25;
  private smoothedCamHeight = 2.7;
  private currentCollisionRisk = 0.0;
  private readonly savedClearColor = new THREE.Color();

  constructor() {
    this.renderTarget = new THREE.WebGLRenderTarget(this.rtSize, this.rtSize, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      depthBuffer: true,
      stencilBuffer: false,
    });

    this.camera.up.set(0, 0, -1);
    this.camera.position.set(0, 6.0, 0);
    this.camera.lookAt(0, 0, 0);

    this.pointGeometry.setAttribute('position', new THREE.BufferAttribute(this.positions, 3));
    this.pointGeometry.setAttribute('color', new THREE.BufferAttribute(this.colors, 3));
    this.pointGeometry.setDrawRange(0, 0);

    this.pointSpriteMat = new THREE.ShaderMaterial({
      uniforms: {
        // World diameter scaled dynamically with adaptive radar camera height
        uPointScale: { value: 18.0 },
        uMinPointPx: { value: 2.4 },
        uMaxPointPx: { value: 6.5 },
      },
      vertexShader: /* glsl */ `
        attribute vec3 color;
        uniform float uPointScale;
        uniform float uMinPointPx;
        uniform float uMaxPointPx;
        varying vec3 vColor;

        void main() {
          vColor = color;
          vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
          float dist = max(-mvPos.z, 0.25);
          gl_PointSize = clamp(uPointScale / dist, uMinPointPx, uMaxPointPx);
          gl_Position = projectionMatrix * mvPos;
        }
      `,
      fragmentShader: /* glsl */ `
        varying vec3 vColor;

        void main() {
          vec2 d = gl_PointCoord - vec2(0.5);
          float r2 = dot(d, d);
          if (r2 > 0.25) discard;
          float alpha = 1.0 - smoothstep(0.12, 0.25, r2);
          gl_FragColor = vec4(vColor, alpha * 0.92);
        }
      `,
      transparent: true,
      depthTest: true,
      depthWrite: false,
      vertexColors: false,
    });

    const points = new THREE.Points(this.pointGeometry, this.pointSpriteMat);
    points.frustumCulled = false;
    this.scene.add(points);

    // Wireframe pyramid frustum pointing along Three.js -Z with apex at local origin (0, 0, 0)

    const apex = [0, 0, 0];
    const zFar = -0.75;
    const hw = 0.55;
    const hh = 0.31;
    const c0 = [-hw, hh, zFar];
    const c1 = [hw, hh, zFar];
    const c2 = [hw, -hh, zFar];
    const c3 = [-hw, -hh, zFar];
    const frustumVerts = new Float32Array([
      ...apex, ...c0, ...apex, ...c1, ...apex, ...c2, ...apex, ...c3,
      ...c0, ...c1, ...c1, ...c2, ...c2, ...c3, ...c3, ...c0,
    ]);
    const frustumGeo = new THREE.BufferGeometry();
    frustumGeo.setAttribute('position', new THREE.BufferAttribute(frustumVerts, 3));
    this.frustumLines = new THREE.LineSegments(
      frustumGeo,
      new THREE.LineBasicMaterial({ color: 0x22ffff })
    );
    this.frustumLines.matrixAutoUpdate = false;
    this.scene.add(this.frustumLines);

    const makeRing = (radius: number, color: number, opacity: number) => {
      const m = new THREE.Mesh(
        new THREE.RingGeometry(radius - 0.02, radius + 0.02, 48),
        new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, transparent: true, opacity })
      );
      m.rotation.x = -Math.PI / 2;
      return m;
    };
    this.ringGroup.add(makeRing(1.0, 0x38bdf8, 0.35));
    this.ringGroup.add(makeRing(2.5, 0x22c55e, 0.28));
    this.scene.add(this.ringGroup);

    this.trailGeometry.setAttribute('position', new THREE.BufferAttribute(this.trailPositions, 3));
    this.trailGeometry.setDrawRange(0, 0);
    const trail = new THREE.Line(
      this.trailGeometry,
      new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.7 })
    );
    trail.frustumCulled = false;
    this.scene.add(trail);

    // 3D holographic beacon marker + expanding ping ring + bearing line in LingBot-Map world space
    this.beaconDiamondMat = new THREE.MeshBasicMaterial({
      color: 0xff9d1c,
      transparent: true,
      opacity: 0.96,
      depthTest: false,
    });
    this.beaconDiamond = new THREE.Mesh(new THREE.OctahedronGeometry(0.16, 0), this.beaconDiamondMat);
    this.beaconDiamond.renderOrder = 6;

    this.beaconRingMat = new THREE.MeshBasicMaterial({
      color: 0xff9d1c,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.8,
      depthTest: false,
    });
    this.beaconRing = new THREE.Mesh(new THREE.RingGeometry(0.18, 0.25, 36), this.beaconRingMat);
    this.beaconRing.rotation.x = -Math.PI / 2;
    this.beaconRing.renderOrder = 5;

    this.beaconGroup.add(this.beaconDiamond);
    this.beaconGroup.add(this.beaconRing);
    this.beaconGroup.visible = false;
    this.scene.add(this.beaconGroup);

    const lineGeo = new THREE.BufferGeometry();
    lineGeo.setAttribute('position', new THREE.BufferAttribute(this.beaconLinePositions, 3));
    this.beaconLineMat = new THREE.LineBasicMaterial({
      color: 0xff9d1c,
      transparent: true,
      opacity: 0.55,
      depthTest: false,
    });
    this.beaconLine = new THREE.Line(lineGeo, this.beaconLineMat);
    this.beaconLine.frustumCulled = false;
    this.beaconLine.visible = false;
    this.beaconLine.renderOrder = 4;
    this.scene.add(this.beaconLine);
  }

  public get texture(): THREE.Texture {
    return this.renderTarget.texture;
  }

  public clear(): void {
    this.pointGeometry.setDrawRange(0, 0);
    this.trailCount = 0;
    this.trailGeometry.setDrawRange(0, 0);
    this.playerPosGl.set(0, 0, 0);
    this.targetUpGl.set(0, 0, -1);
    this.currentUpGl.set(0, 0, -1);
    this.adaptiveHalfSpan = 1.25;
    this.smoothedCamHeight = 2.7;
    this.currentCollisionRisk = 0.0;
    this.frustumPoseMat.identity();
    this.frustumLines.matrix.identity();
    this.frustumLines.matrixWorldNeedsUpdate = true;
    this.ringGroup.position.set(0, 0, 0);
    this.ringGroup.scale.setScalar(0.5);
    this.hasActiveBeacon = false;
    this.beaconProximity = 0.0;
    this.beaconInRange = false;
    this.beaconPulsePhase = 0.0;
    this.beaconGroup.visible = false;
    this.beaconLine.visible = false;
    this.camera.up.set(0, 0, -1);
    this.camera.position.set(0, 2.7, 0);
    this.camera.lookAt(0, 0, 0);
  }

  public updateBeacon(
    xyzOpenCv: [number, number, number] | null | undefined,
    proximity: number,
    inRange: boolean,
    accentHex = 0xff9d1c
  ): void {
    if (!xyzOpenCv || xyzOpenCv.length < 3 || !xyzOpenCv.every((v) => Number.isFinite(v))) {
      this.hasActiveBeacon = false;
      this.beaconProximity = 0.0;
      this.beaconInRange = false;
      this.beaconGroup.visible = false;
      this.beaconLine.visible = false;
      return;
    }
    // Same basis similarity transform B_3 = diag(1, -1, -1) used for point cloud & pose_map_c2w
    this.beaconPosGl.set(xyzOpenCv[0], -xyzOpenCv[1], -xyzOpenCv[2]);
    this.hasActiveBeacon = true;
    this.beaconProximity = THREE.MathUtils.clamp(proximity, 0, 1);
    this.beaconInRange = inRange;
    this.beaconGroup.position.copy(this.beaconPosGl);
    this.beaconGroup.visible = true;
    this.beaconLine.visible = true;

    const col = inRange ? 0xfff3b0 : accentHex;
    this.beaconDiamondMat.color.setHex(col);
    this.beaconRingMat.color.setHex(accentHex);
    this.beaconLineMat.color.setHex(accentHex);
    this.beaconLineMat.opacity = inRange ? 0.85 : 0.42 + 0.35 * this.beaconProximity;
  }

  public ingestMapUpdate(msg: MapUpdateMsg): void {
    this.currentCollisionRisk = THREE.MathUtils.clamp(Number(msg.collision_risk ?? 0), 0, 1);

    const pts = msg.points_xyz;
    const rgb = msg.points_rgb;
    if (Array.isArray(pts) && Array.isArray(rgb)) {
      const n = Math.min(pts.length, rgb.length, this.maxPoints);
      for (let i = 0; i < n; i++) {
        const p = pts[i];
        const c = rgb[i];
        this.positions[i * 3] = p[0];
        this.positions[i * 3 + 1] = -p[1];
        this.positions[i * 3 + 2] = -p[2];
        this.colors[i * 3] = (c[0] ?? 200) / 255;
        this.colors[i * 3 + 1] = (c[1] ?? 200) / 255;
        this.colors[i * 3 + 2] = (c[2] ?? 200) / 255;
      }
      this.pointGeometry.setDrawRange(0, n);
      (this.pointGeometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
      (this.pointGeometry.getAttribute('color') as THREE.BufferAttribute).needsUpdate = true;
    }

    const pose = msg.pose_map_c2w;
    if (Array.isArray(pose) && pose.length >= 4) {
      this.tmpMat4.set(
        pose[0][0], pose[0][1], pose[0][2], pose[0][3],
        pose[1][0], pose[1][1], pose[1][2], pose[1][3],
        pose[2][0], pose[2][1], pose[2][2], pose[2][3],
        0, 0, 0, 1
      );
      this.frustumPoseMat.multiplyMatrices(this.basis4, this.tmpMat4).multiply(this.basis4);
      this.playerPosGl.set(pose[0][3], -pose[1][3], -pose[2][3]);

      // Heading-Up vector in Three.js XZ plane: B_3 * (pose_cv column 2) = (fx, -fy, -fz)
      const fxGl = Number(pose[0][2]);
      const fzGl = -Number(pose[2][2]);
      const fn = Math.hypot(fxGl, fzGl);
      if (Number.isFinite(fn) && fn > 1e-4) {
        this.targetUpGl.set(fxGl / fn, 0, fzGl / fn);
      }

      if (this.trailCount >= this.trailMax) {
        this.trailPositions.copyWithin(0, 3);
        this.trailCount = this.trailMax - 1;
      }
      this.trailPositions[this.trailCount * 3] = this.playerPosGl.x;
      this.trailPositions[this.trailCount * 3 + 1] = this.playerPosGl.y;
      this.trailPositions[this.trailCount * 3 + 2] = this.playerPosGl.z;
      this.trailCount += 1;
      this.trailGeometry.setDrawRange(0, this.trailCount);
      (this.trailGeometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    }

    // Estimate 75th-percentile XZ cloud spread around the player for adaptive radar zoom
    if (Array.isArray(pts) && pts.length >= 8) {
      const sampleCount = Math.min(pts.length, 160);
      const stride = Math.max(1, Math.floor(pts.length / sampleCount));
      const dists: number[] = [];
      for (let i = 0; i < pts.length; i += stride) {
        const dx = pts[i][0] - this.playerPosGl.x;
        const dz = -pts[i][2] - this.playerPosGl.z;
        const r = Math.hypot(dx, dz);
        if (Number.isFinite(r) && r > 0.05) {
          dists.push(r);
        }
      }
      if (dists.length >= 4) {
        dists.sort((a, b) => a - b);
        const p75 = dists[Math.min(dists.length - 1, Math.floor(dists.length * 0.72))];
        const spanSample = THREE.MathUtils.clamp(p75 * 1.15, 0.55, 6.5);
        this.adaptiveHalfSpan = this.adaptiveHalfSpan * 0.72 + spanSample * 0.28;
      }
    }
  }

  public renderToTarget(renderer: THREE.WebGLRenderer, dtSec: number): void {
    const dt = Math.min(Math.max(dtSec, 0), 0.1);
    const alpha = 1.0 - Math.exp(-8.0 * dt);

    // Ensure radar half-span comfortably frames both the local point cloud and the active beacon
    let desiredHalfSpan = this.adaptiveHalfSpan;
    if (this.hasActiveBeacon) {
      const bDist = Math.hypot(
        this.beaconPosGl.x - this.playerPosGl.x,
        this.beaconPosGl.z - this.playerPosGl.z
      );
      desiredHalfSpan = Math.max(desiredHalfSpan, Math.min(7.5, Math.max(0.55, bDist * 1.75)));
    }
    // vFOV = 50 deg -> tan(25 deg) ~= 0.4663 -> camHeight = halfSpan / tan(25 deg)
    const targetCamHeight = THREE.MathUtils.clamp(desiredHalfSpan / 0.4663, 1.15, 16.0);
    this.smoothedCamHeight += (targetCamHeight - this.smoothedCamHeight) * alpha;

    // Smooth Heading-Up camera orientation so windshield forward always points UP on radar
    this.currentUpGl.lerp(this.targetUpGl, 1.0 - Math.exp(-10.0 * dt));
    if (this.currentUpGl.lengthSq() < 1e-4) {
      this.currentUpGl.copy(this.targetUpGl);
    } else {
      this.currentUpGl.normalize();
    }
    this.camera.up.copy(this.currentUpGl);

    this.targetCamPos.set(
      this.playerPosGl.x,
      this.playerPosGl.y + this.smoothedCamHeight,
      this.playerPosGl.z
    );
    this.camera.position.lerp(this.targetCamPos, alpha);
    this.camera.lookAt(this.playerPosGl);

    // Scale frustum, range rings, points, and beacon proportionally to adaptive radar zoom
    const viewScale = this.smoothedCamHeight / 5.5;
    this.scaleMat.makeScale(viewScale, viewScale, viewScale);
    this.frustumLines.matrix.multiplyMatrices(this.frustumPoseMat, this.scaleMat);
    this.frustumLines.matrixWorldNeedsUpdate = true;

    this.ringGroup.position.copy(this.playerPosGl);
    this.ringGroup.scale.setScalar((this.smoothedCamHeight * 0.4663) / 2.6);
    this.pointSpriteMat.uniforms.uPointScale.value = 34.0 * viewScale;

    if (this.hasActiveBeacon) {
      const rate = this.beaconInRange ? 2.6 : 0.9 + 1.4 * this.beaconProximity;
      this.beaconPulsePhase = (this.beaconPulsePhase + dt * rate) % 1.0;
      this.beaconDiamond.rotation.y += dt * (this.beaconInRange ? 4.2 : 2.1);
      const bobScale = (this.beaconInRange ? 1.25 : 0.95) * viewScale;
      this.beaconDiamond.scale.setScalar(bobScale);
      const ringScale = (0.7 + this.beaconPulsePhase * (this.beaconInRange ? 2.4 : 1.9)) * viewScale;
      this.beaconRing.scale.setScalar(ringScale);
      this.beaconRingMat.opacity = (1.0 - this.beaconPulsePhase) * (this.beaconInRange ? 0.95 : 0.72);

      this.beaconLinePositions[0] = this.playerPosGl.x;
      this.beaconLinePositions[1] = this.playerPosGl.y;
      this.beaconLinePositions[2] = this.playerPosGl.z;
      this.beaconLinePositions[3] = this.beaconPosGl.x;
      this.beaconLinePositions[4] = this.beaconPosGl.y;
      this.beaconLinePositions[5] = this.beaconPosGl.z;
      (this.beaconLine.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    }

    const prevTarget = renderer.getRenderTarget();
    const prevScissorTest = renderer.getScissorTest();
    renderer.getClearColor(this.savedClearColor);
    const prevClearAlpha = renderer.getClearAlpha();

    renderer.setRenderTarget(this.renderTarget);
    renderer.setScissorTest(false);
    renderer.setClearColor(this.currentCollisionRisk > 0.55 ? 0x3b0712 : 0x060b14, 1.0);
    renderer.clear();
    renderer.render(this.scene, this.camera);

    renderer.setRenderTarget(prevTarget);
    renderer.setScissorTest(prevScissorTest);
    renderer.setClearColor(this.savedClearColor, prevClearAlpha);
  }
}
