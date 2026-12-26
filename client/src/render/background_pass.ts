import * as THREE from 'three';
import type { CasMode } from '../protocol.ts';

/**
 * Fullscreen Neural Background Pass:
 *   1. Exact Fragment-Shader 2D Rotational Homography Latency Hiding
 *   2. Viewport Cover Aspect Preservation (Zero Stretch)
 *   3. 5-Tap AMD FidelityFX Contrast-Adaptive Sharpening (CAS) with Live Split-Screen Comparison
 *   4. Diegetic Pulse-Scan Wave Ring & Collision Vignette Post-FX
 *
 * Mathematical Derivation:
 * - Source video texture has OpenCV pixel coordinates (u in [0,1] left->right, v in [0,1] top->bottom).
 *   With `streamTexture.flipY = false`, ImageBitmap row 0 (top) uploads to texture coord t = 0,
 *   so Three.js plane `vUv` maps to OpenCV image UV via `cvUv = vec2(vUv.x, 1.0 - vUv.y)`.
 * - Let K be the normalized pinhole intrinsics with `hFOV = 90 deg` (`fx_tex = 0.5`, `fy_tex = fx_tex * aspect_tex`).
 *   A screen pixel corresponds to a local camera ray:
 *     d_local = [ (cvUv.x - 0.5) / fx_view, (cvUv.y - 0.5) / fy_view, 1 ]^T.
 * - Given residual rotation DeltaR = R_ack^T * R_local between the acknowledged video frame pose
 *   and the current local player head orientation:
 *     d_ack = DeltaR * d_local,
 *     u_src = fx_tex * (d_ack.x / d_ack.z) + 0.5,
 *     v_src = fy_tex * (d_ack.y / d_ack.z) + 0.5.
 * - Computing this warp per-fragment eliminates the diagonal interpolation fold caused by
 *   applying perspective homography only at the 4 vertices of a 2-triangle quad.
 */
export function warpRayHomography(
  cvU: number,
  cvV: number,
  deltaR: THREE.Matrix3,
  texAspect = 832 / 464,
  viewAspect = 832 / 464
): { u: number; v: number; z: number } {
  const fxTex = 0.5;
  const fyTex = 0.5 * texAspect;
  const coverScale = Math.max(viewAspect / texAspect, 1.0);
  const fyView = fyTex * coverScale;
  const fxView = fyView / viewAspect;

  const ray = new THREE.Vector3((cvU - 0.5) / fxView, (cvV - 0.5) / fyView, 1.0).applyMatrix3(deltaR);
  const invZ = 1.0 / Math.max(ray.z, 0.05);
  return {
    u: fxTex * ray.x * invZ + 0.5,
    v: fyTex * ray.y * invZ + 0.5,
    z: ray.z,
  };
}

export class BackgroundPass {
  public readonly scene = new THREE.Scene();
  public readonly camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  public readonly texture = new THREE.Texture();
  public readonly material: THREE.ShaderMaterial;

  private texWidth = 832;
  private texHeight = 464;
  public casMode: CasMode = 'on';
  public casStrength = 0.72;

  constructor(viewWidth: number, viewHeight: number) {
    this.texture.flipY = false;
    this.texture.wrapS = THREE.ClampToEdgeWrapping;
    this.texture.wrapT = THREE.ClampToEdgeWrapping;
    this.texture.minFilter = THREE.LinearFilter;
    this.texture.magFilter = THREE.LinearFilter;

    this.material = new THREE.ShaderMaterial({
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uTexture: { value: this.texture },
        uDeltaR: { value: new THREE.Matrix3() },
        uTexelSize: { value: new THREE.Vector2(1 / this.texWidth, 1 / this.texHeight) },
        uTexAspect: { value: this.texWidth / this.texHeight },
        uViewAspect: { value: Math.max(0.2, viewWidth / Math.max(1, viewHeight)) },
        uCasStrength: { value: this.casStrength },
        uCasSplit: { value: 0.0 },
        uScanPulse: { value: 0.0 },
        uHasFrame: { value: 0.0 },
        uCollisionRisk: { value: 0.0 },
        uBeaconProximity: { value: 0.0 },
        uBeaconInRange: { value: 0.0 },
        uBeaconAccent: { value: new THREE.Color(0xff9d1c) },
        uTime: { value: 0.0 },
      },
      vertexShader: /* glsl */ `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = vec4(position.xy, 0.0, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform sampler2D uTexture;
        uniform mat3 uDeltaR;
        uniform vec2 uTexelSize;
        uniform float uTexAspect;
        uniform float uViewAspect;
        uniform float uCasStrength;
        uniform float uCasSplit;
        uniform float uScanPulse;
        uniform float uHasFrame;
        uniform float uCollisionRisk;
        uniform float uBeaconProximity;
        uniform float uBeaconInRange;
        uniform vec3 uBeaconAccent;
        uniform float uTime;
        varying vec2 vUv;

        vec3 sampleCas(sampler2D tex, vec2 uv, vec2 ts, float strength) {
          vec3 c = texture2D(tex, uv).rgb;
          if (strength <= 0.01) return c;
          vec3 n = texture2D(tex, uv + vec2(0.0, -ts.y)).rgb;
          vec3 s = texture2D(tex, uv + vec2(0.0, ts.y)).rgb;
          vec3 w = texture2D(tex, uv + vec2(-ts.x, 0.0)).rgb;
          vec3 e = texture2D(tex, uv + vec2(ts.x, 0.0)).rgb;

          vec3 mn = min(min(min(n, s), min(w, e)), c);
          vec3 mx = max(max(max(n, s), max(w, e)), c);
          vec3 rcpM = 1.0 / max(mx, vec3(1e-4));
          vec3 amp = clamp(min(mn, 1.0 - mx) * rcpM, 0.0, 1.0);
          amp = sqrt(amp);

          float peak = -1.0 / mix(8.0, 5.0, clamp(strength, 0.0, 1.0));
          vec3 weight = amp * peak;
          vec3 outCol = (c + weight * (n + s + w + e)) / max(1.0 + 4.0 * weight, vec3(1e-4));
          return clamp(outCol, 0.0, 1.0);
        }

        void main() {
          if (uHasFrame < 0.5) {
            vec2 grid = abs(fract(vUv * vec2(16.0, 9.0) - 0.5) - 0.5) / max(fwidth(vUv * vec2(16.0, 9.0)), vec2(1e-4));
            float line = 1.0 - min(min(grid.x, grid.y), 1.0);
            vec3 bg = mix(vec3(0.025, 0.04, 0.065), vec3(0.06, 0.16, 0.24), line * 0.35);
            gl_FragColor = vec4(bg, 1.0);
            return;
          }

          // OpenCV pixel UV: (0,0) top-left -> (1,1) bottom-right
          vec2 cvUv = vec2(vUv.x, 1.0 - vUv.y);

          // Exact hFOV=90deg normalized intrinsics + cover aspect fit
          float fxTex = 0.5;
          float fyTex = 0.5 * uTexAspect;
          float coverScale = max(uViewAspect / uTexAspect, 1.0);
          float fyView = fyTex * coverScale;
          float fxView = fyView / uViewAspect;

          vec3 rayLocal = vec3((cvUv.x - 0.5) / fxView, (cvUv.y - 0.5) / fyView, 1.0);
          vec3 rayAck = uDeltaR * rayLocal;

          float invZ = 1.0 / max(rayAck.z, 0.05);
          vec2 srcUv = vec2(fxTex * rayAck.x * invZ + 0.5, fyTex * rayAck.y * invZ + 0.5);

          vec2 edge = min(srcUv, 1.0 - srcUv);
          float validMask = smoothstep(-0.005, 0.02, min(edge.x, edge.y));
          vec2 clampedUv = clamp(srcUv, uTexelSize * 0.5, 1.0 - uTexelSize * 0.5);

          // Split comparison: left half raw Bilinear, right half 5-tap AMD CAS
          float effStrength = (uCasSplit > 0.5 && vUv.x < 0.5) ? 0.0 : uCasStrength;
          vec3 col = sampleCas(uTexture, clampedUv, uTexelSize, effStrength);
          col *= mix(0.15, 1.0, validMask);

          // Crisp divider line when CAS Split-Screen comparison is active
          if (uCasSplit > 0.5) {
            float divDist = abs(vUv.x - 0.5);
            float divider = 1.0 - smoothstep(0.0008, 0.0022, divDist);
            col = mix(col, vec3(0.22, 0.88, 0.98), divider * 0.85);
          }

          // Expanding tactical radar-pulse wave ring (uScanPulse in (0, 1])
          vec2 aspectDelta = (vUv - vec2(0.5)) * vec2(uViewAspect, 1.0);
          float radial = length(aspectDelta);
          if (uScanPulse > 0.005 && uScanPulse < 0.995) {
            float ringR = uScanPulse * 1.15;
            float ringBand = 1.0 - smoothstep(0.01, 0.065, abs(radial - ringR));
            float trail = (1.0 - smoothstep(0.0, 0.22, ringR - radial)) * step(radial, ringR);
            float fade = (1.0 - uScanPulse);
            vec3 scanTint = vec3(0.14, 0.90, 0.98);
            col += scanTint * (ringBand * 0.55 + trail * 0.14) * fade;
          }

          // Subtle peripheral vignette + collision alert pulse + Pass-1 tactical beacon signal halo
          // Rendered strictly in Pass 1 behind the depth-isolated 3D PBR cockpit (never washes over armor).
          float dist = length(vUv - vec2(0.5));
          float vig = smoothstep(0.32, 0.85, dist);
          float pulse = 0.82 + 0.18 * sin(uTime * 11.0);
          vec3 alertTint = vec3(0.80, 0.06, 0.04) * pulse;
          col = mix(col, alertTint, vig * clamp(uCollisionRisk, 0.0, 1.0) * 0.58);

          if (uBeaconProximity > 0.01) {
            float safeFactor = 1.0 - smoothstep(0.35, 0.62, uCollisionRisk);
            float beaconVig = smoothstep(0.38, 0.85, dist);
            float bHz = mix(0.8, 3.0, clamp(uBeaconProximity, 0.0, 1.0));
            float bWave = 0.40 + 0.60 * (0.5 + 0.5 * sin(uTime * bHz * 6.2831853));
            float lockBreath = 0.86 + 0.14 * sin(uTime * 6.5);
            float glowStrength = uBeaconInRange > 0.5
              ? (0.42 * lockBreath)
              : (0.28 * clamp(uBeaconProximity, 0.0, 1.0) * bWave);
            col += uBeaconAccent * beaconVig * glowStrength * safeFactor;
          }

          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });

    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.material);
    this.scene.add(quad);
  }

  public cycleCasMode(): CasMode {
    if (this.casMode === 'on') {
      this.casMode = 'split';
    } else if (this.casMode === 'split') {
      this.casMode = 'off';
    } else {
      this.casMode = 'on';
    }
    return this.casMode;
  }

  public setVideoResolution(width: number, height: number): void {
    if (width <= 0 || height <= 0) return;
    this.texWidth = width;
    this.texHeight = height;
    this.material.uniforms.uTexelSize.value.set(1 / width, 1 / height);
    this.material.uniforms.uTexAspect.value = width / height;
  }

  public setViewportSize(width: number, height: number): void {
    this.material.uniforms.uViewAspect.value = Math.max(0.2, width / Math.max(1, height));
  }

  public update(params: {
    deltaR: THREE.Matrix3;
    hasFrame: boolean;
    collisionRisk: number;
    scanPulse: number;
    beaconProximity?: number;
    beaconInRange?: boolean;
    beaconAccentHex?: number;
    timeSec: number;
  }): void {
    this.material.uniforms.uDeltaR.value.copy(params.deltaR);
    this.material.uniforms.uHasFrame.value = params.hasFrame ? 1.0 : 0.0;
    this.material.uniforms.uCollisionRisk.value = params.collisionRisk;
    this.material.uniforms.uScanPulse.value = params.scanPulse;
    this.material.uniforms.uBeaconProximity.value = THREE.MathUtils.clamp(params.beaconProximity ?? 0.0, 0.0, 1.0);
    this.material.uniforms.uBeaconInRange.value = params.beaconInRange ? 1.0 : 0.0;
    if (params.beaconAccentHex !== undefined) {
      this.material.uniforms.uBeaconAccent.value.setHex(params.beaconAccentHex);
    }
    this.material.uniforms.uCasStrength.value = this.casMode === 'off' ? 0.0 : this.casStrength;
    this.material.uniforms.uCasSplit.value = this.casMode === 'split' ? 1.0 : 0.0;
    this.material.uniforms.uTime.value = params.timeSec;
  }
}
