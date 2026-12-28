import * as THREE from 'three';
import type { ControlMode } from '../protocol.ts';

/**
 * SE(3) Camera Kinematics & Latency-Residual Tracker.
 *
 * Coordinate Conventions & Mathematical Derivations:
 * 1. OpenCV World & Camera Frame (matches `server/control.py` and `docs/protocol.md` v0.2):
 *    +X = right, +Y = down, +Z = forward (optical axis).
 *    Camera-to-world orientation parameterized by Euler angles (yaw psi, pitch theta):
 *      R_c2w(psi, theta) = R_y(psi) * R_x(theta)
 *        [ cos(psi)   sin(psi)*sin(theta)   sin(psi)*cos(theta) ]
 *      = [    0            cos(theta)            -sin(theta)    ]
 *        [-sin(psi)   cos(psi)*sin(theta)   cos(psi)*cos(theta) ]
 *    Forward axis f = R[:, 2] = [sin(psi)*cos(theta), -sin(theta), cos(psi)*cos(theta)]^T:
 *      - psi > 0 turns right (+X), theta > 0 pitches up (-Y in OpenCV).
 *      - Mouse down (movementY > 0) decrements theta (look down), matching `server/control.py`.
 *
 * 2. OpenCV <-> Three.js / WebGL Basis Change:
 *    Three.js uses (+X right, +Y up, -Z forward), related by B = diag(1, -1, -1, 1):
 *      T_gl = B * T_cv * B^{-1}  (where B^{-1} = B, det(B_3) = +1).
 *
 * 3. Server Kinematics Parity & C^1 Titan Inertia Smoothing:
 *    - Angular speed bounded to <= MAX_ROT_RAD_PER_S (24 deg/s = 6.0 deg per 0.25 s latent).
 *    - Translation speed: WALK_SPEED = 0.88/s (0.22 per 0.25 s latent),
 *      SPRINT_SPEED = 1.40/s (0.35 per 0.25 s latent), matching `server/control.py`.
 *    - Asymmetric first-order exponential velocity/angular-velocity smoothing
 *      (attack tau > release tau) eliminates abrupt square-wave impulses that destabilize
 *      LingBot-World's local_attn_size=18 KV-cache while still settling crisply on key release.
 *    - Coupled turn-translation attenuation reduces translation up to 35% during peak turns.
 *    - Extrapolates 4 future latents at dt_k = (k + 1) * 0.25 s (k = 0..3) using the smoothed
 *      linear & angular velocities so `server/control.py` extracts latency-immune relative steps.
 *
 * 4. Homography Residual Rotation:
 *    Given acknowledged frame pose R_ack and current player orientation R_local:
 *      DeltaR = R_ack^T * R_local
 *    transforms a local camera ray d_local into the acknowledged frame's camera ray d_ack.
 *
 * 5. Mouse Residual Backlog:
 *    Raw mouse delta is converted to radians and bounded to <= MAX_PENDING_MOUSE_RAD (~8 deg),
 *    then rapidly decayed and passed through the angular-velocity damper so quick hand flicks
 *    neither spike LingBot-World nor leave lingering post-release drift.
 */

export const MAX_ROT_RAD_PER_S = THREE.MathUtils.degToRad(24); // 24 deg/s matching server/control.py
export const WALK_SPEED = 0.88; // 0.22 per 0.25 s latent
export const SPRINT_SPEED = 1.4; // 0.35 per 0.25 s latent
export const CALIBRATION_MS = 1000;
export const MOUSE_SENS_RAD_PER_PX = 0.0016;

// Bounded mouse backlog (~7.7 deg) drained cleanly at <= 24 deg/s with 0% forced deletion
// so normal flicks are fully preserved and settle naturally within ~0.38 s on release.
export const MAX_PENDING_MOUSE_RAD = 0.135;

// Light single-stage attack/release smoothing (eliminates square-wave spikes without adding sluggish lag)
const MOVE_ATTACK_TAU_SEC = 0.09;
const MOVE_RELEASE_TAU_SEC = 0.06;
const ROT_ATTACK_TAU_SEC = 0.045;
const ROT_RELEASE_TAU_SEC = 0.022;
const TURN_TRANSLATION_DAMPING = 0.35;

export interface PoseRecord {
  eventId: number;
  yaw: number;
  pitch: number;
  sentMs: number;
}

export interface ExtrapolatedVelocity {
  vx: number;
  vy: number;
  vz: number;
  vyaw: number;
  vpitch: number;
}

export function buildRotationC2W(yaw: number, pitch: number): THREE.Matrix3 {
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const m = new THREE.Matrix3();
  m.set(
    cy, sy * sp, sy * cp,
    0, cp, -sp,
    -sy, cy * sp, cy * cp
  );
  return m;
}

export function buildPoseMatrix4x4(
  x: number,
  y: number,
  z: number,
  yaw: number,
  pitch: number
): number[][] {
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  return [
    [cy, sy * sp, sy * cp, x],
    [0.0, cp, -sp, y],
    [-sy, cy * sp, cy * cp, z],
    [0.0, 0.0, 0.0, 1.0],
  ];
}

export function extractPoseFromC2W(pose: number[][]): {
  x: number;
  y: number;
  z: number;
  yaw: number;
  pitch: number;
} | null {
  if (!pose || pose.length < 3 || pose[0].length < 4) return null;
  const fx = pose[0][2];
  const fy = pose[1][2];
  const fz = pose[2][2];
  const pitch = Math.asin(THREE.MathUtils.clamp(-fy, -1.0, 1.0));
  const yaw = Math.atan2(fx, fz);
  return {
    x: pose[0][3],
    y: pose[1][3],
    z: pose[2][3],
    yaw,
    pitch,
  };
}

export class CameraSE3Controller {
  public x = 0;
  public y = 0;
  public z = 0;
  public yaw = 0;
  public pitch = 0;

  public mode: ControlMode = 'se3_pose';
  public readonly activeKeys = new Set<string>();

  private calibratingUntilMs = 0;
  private needsPostCalibSync = false;
  private pendingMouseDx = 0;
  private pendingMouseDy = 0;
  private pendingMouseYawRad = 0;
  private pendingMousePitchRad = 0;
  private dirty = false;

  // Smoothed camera-local linear speeds (units/s) & angular velocities (rad/s)
  private smoothFwdSpeed = 0;
  private smoothStrafeSpeed = 0;
  private smoothVertSpeed = 0;
  private smoothVyaw = 0;
  private smoothVpitch = 0;
  private wasInMotion = false;

  private readonly history: PoseRecord[] = [];
  private lastAckRttMs = 0;
  private lastMotionStep = { forward: 0, strafe: 0, dyaw: 0, dpitch: 0 };
  private smoothWarpYaw = 0;
  private smoothWarpPitch = 0;

  public get isDirty(): boolean {
    return this.dirty;
  }

  public get hasActiveMotion(): boolean {
    return (
      this.activeKeys.size > 0 ||
      this.dirty ||
      Math.abs(this.pendingMouseYawRad) > 1e-4 ||
      Math.abs(this.pendingMousePitchRad) > 1e-4 ||
      Math.abs(this.smoothFwdSpeed) > 1e-3 ||
      Math.abs(this.smoothStrafeSpeed) > 1e-3 ||
      Math.abs(this.smoothVertSpeed) > 1e-3 ||
      Math.abs(this.smoothVyaw) > 1e-3 ||
      Math.abs(this.smoothVpitch) > 1e-3
    );
  }

  private resetSmoothedVelocities(): void {
    this.smoothFwdSpeed = 0;
    this.smoothStrafeSpeed = 0;
    this.smoothVertSpeed = 0;
    this.smoothVyaw = 0;
    this.smoothVpitch = 0;
    this.wasInMotion = false;
  }

  public startCalibration(nowMs: number): void {
    this.calibratingUntilMs = nowMs + CALIBRATION_MS;
    this.needsPostCalibSync = true;
    this.pendingMouseDx = 0;
    this.pendingMouseDy = 0;
    this.pendingMouseYawRad = 0;
    this.pendingMousePitchRad = 0;
    this.resetSmoothedVelocities();
    this.dirty = false;
  }

  public resetAll(nowMs: number): void {
    this.x = 0;
    this.y = 0;
    this.z = 0;
    this.yaw = 0;
    this.pitch = 0;
    this.history.length = 0;
    this.lastAckRttMs = 0;
    this.smoothWarpYaw = 0;
    this.smoothWarpPitch = 0;
    this.lastMotionStep = { forward: 0, strafe: 0, dyaw: 0, dpitch: 0 };
    this.startCalibration(nowMs);
  }

  public isCalibrating(nowMs: number): boolean {
    return nowMs < this.calibratingUntilMs;
  }

  public calibrationRemainingSeconds(nowMs: number): number {
    return Math.max(0, (this.calibratingUntilMs - nowMs) / 1000);
  }

  public get ackRttMs(): number {
    return this.lastAckRttMs;
  }

  public get motionRates(): { forward: number; strafe: number; dyaw: number; dpitch: number } {
    return this.lastMotionStep;
  }

  public handleKeyDown(rawKey: string): boolean {
    const key = rawKey.toUpperCase();
    if (this.activeKeys.has(key)) return false;
    this.activeKeys.add(key);
    return true;
  }

  public handleKeyUp(rawKey: string): boolean {
    const key = rawKey.toUpperCase();
    return this.activeKeys.delete(key);
  }

  public clearInputs(): void {
    this.activeKeys.clear();
    this.pendingMouseDx = 0;
    this.pendingMouseDy = 0;
    this.pendingMouseYawRad = 0;
    this.pendingMousePitchRad = 0;
    this.resetSmoothedVelocities();
    this.dirty = true;
  }

  public accumulateMouse(movementX: number, movementY: number, nowMs: number): void {
    if (this.isCalibrating(nowMs)) return;
    if (movementX === 0 && movementY === 0) return;

    this.pendingMouseDx += movementX;
    this.pendingMouseDy += movementY;

    const dyaw = movementX * MOUSE_SENS_RAD_PER_PX;
    // OpenCV pitch > 0 = up; mouse down (movementY > 0) decrements pitch (matches server/control.py)
    const dpitch = -movementY * MOUSE_SENS_RAD_PER_PX;

    // Cap backlog so a single fast swipe cannot leave seconds of slow residual turning.
    this.pendingMouseYawRad = THREE.MathUtils.clamp(
      this.pendingMouseYawRad + dyaw,
      -MAX_PENDING_MOUSE_RAD,
      MAX_PENDING_MOUSE_RAD
    );
    this.pendingMousePitchRad = THREE.MathUtils.clamp(
      this.pendingMousePitchRad + dpitch,
      -MAX_PENDING_MOUSE_RAD,
      MAX_PENDING_MOUSE_RAD
    );
    this.dirty = true;
  }

  /**
   * Called when calibration completes and a fresh frame pose is available from the server.
   * Aligns local SE(3) origin to the server's post-intro-sweep pose to guarantee zero snapback.
   */
  public syncFromServerPoseIfNeeded(nowMs: number, framePoseC2W?: number[][]): boolean {
    if (this.isCalibrating(nowMs) || !this.needsPostCalibSync) return false;
    if (!framePoseC2W) return false;
    const parsed = extractPoseFromC2W(framePoseC2W);
    if (!parsed) return false;
    this.x = parsed.x;
    this.y = parsed.y;
    this.z = parsed.z;
    this.yaw = parsed.yaw;
    this.pitch = parsed.pitch;
    this.needsPostCalibSync = false;
    this.pendingMouseDx = 0;
    this.pendingMouseDy = 0;
    this.pendingMouseYawRad = 0;
    this.pendingMousePitchRad = 0;
    return true;
  }

  /**
   * Advances local camera kinematics by `dt` seconds with asymmetric C^1 exponential smoothing
   * and coupled turn-translation damping while honoring the server's <= 24 deg/s limit.
   */
  public step(dtSec: number, nowMs: number): void {
    const dt = Math.min(Math.max(dtSec, 0), 0.1);
    if (this.isCalibrating(nowMs) || this.needsPostCalibSync || dt <= 1e-6) {
      this.pendingMouseYawRad = 0;
      this.pendingMousePitchRad = 0;
      this.resetSmoothedVelocities();
      this.lastMotionStep = { forward: 0, strafe: 0, dyaw: 0, dpitch: 0 };
      return;
    }

    const maxRotStep = MAX_ROT_RAD_PER_S * dt;

    let keyYawAxis = 0;
    let keyPitchAxis = 0;
    if (this.activeKeys.has('J') || this.activeKeys.has('ARROWLEFT')) keyYawAxis -= 1;
    if (this.activeKeys.has('L') || this.activeKeys.has('ARROWRIGHT')) keyYawAxis += 1;
    if (this.activeKeys.has('I') || this.activeKeys.has('ARROWUP')) keyPitchAxis += 1;
    if (this.activeKeys.has('K') || this.activeKeys.has('ARROWDOWN')) keyPitchAxis -= 1;

    // Drain mouse backlog cleanly at <= MAX_ROT_RAD_PER_S with zero forced deletion
    const mouseStepYaw = THREE.MathUtils.clamp(
      this.pendingMouseYawRad,
      -maxRotStep,
      maxRotStep
    );
    const mouseStepPitch = THREE.MathUtils.clamp(
      this.pendingMousePitchRad,
      -maxRotStep,
      maxRotStep
    );

    this.pendingMouseYawRad = THREE.MathUtils.clamp(
      this.pendingMouseYawRad - mouseStepYaw,
      -MAX_PENDING_MOUSE_RAD,
      MAX_PENDING_MOUSE_RAD
    );
    this.pendingMousePitchRad = THREE.MathUtils.clamp(
      this.pendingMousePitchRad - mouseStepPitch,
      -MAX_PENDING_MOUSE_RAD,
      MAX_PENDING_MOUSE_RAD
    );
    if (Math.abs(this.pendingMouseYawRad) < 1e-5) this.pendingMouseYawRad = 0;
    if (Math.abs(this.pendingMousePitchRad) < 1e-5) this.pendingMousePitchRad = 0;

    // Combine mouse + keyboard desired angular rates and apply asymmetric attack/release smoothing
    const targetVyaw = THREE.MathUtils.clamp(
      mouseStepYaw / dt + keyYawAxis * MAX_ROT_RAD_PER_S,
      -MAX_ROT_RAD_PER_S,
      MAX_ROT_RAD_PER_S
    );
    const targetVpitch = THREE.MathUtils.clamp(
      mouseStepPitch / dt + keyPitchAxis * MAX_ROT_RAD_PER_S,
      -MAX_ROT_RAD_PER_S,
      MAX_ROT_RAD_PER_S
    );

    const smoothAxis = (cur: number, target: number, attackTau: number, releaseTau: number): number => {
      const accelerating = Math.abs(target) > Math.abs(cur) && target * cur >= 0;
      const tau = accelerating ? attackTau : releaseTau;
      const alpha = 1.0 - Math.exp(-dt / tau);
      const next = cur + (target - cur) * alpha;
      return Math.abs(next) < 1e-4 && Math.abs(target) < 1e-4 ? 0 : next;
    };

    this.smoothVyaw = smoothAxis(this.smoothVyaw, targetVyaw, ROT_ATTACK_TAU_SEC, ROT_RELEASE_TAU_SEC);
    this.smoothVpitch = smoothAxis(this.smoothVpitch, targetVpitch, ROT_ATTACK_TAU_SEC, ROT_RELEASE_TAU_SEC);

    const dyaw = THREE.MathUtils.clamp(this.smoothVyaw * dt, -maxRotStep, maxRotStep);
    const dpitch = THREE.MathUtils.clamp(this.smoothVpitch * dt, -maxRotStep, maxRotStep);

    this.yaw += dyaw;
    this.pitch = THREE.MathUtils.clamp(this.pitch + dpitch, -0.75, 0.75);

    const sprinting = this.activeKeys.has('SHIFT');
    const baseSpeed = sprinting ? SPRINT_SPEED : WALK_SPEED;
    // Coupled motion budget: attenuate translation slightly during peak turning to protect attention overlap
    const turnFrac = Math.min(1.0, Math.hypot(this.smoothVyaw, this.smoothVpitch) / MAX_ROT_RAD_PER_S);
    const speed = baseSpeed * (1.0 - TURN_TRANSLATION_DAMPING * turnFrac);

    let fwdAxis = 0;
    let strafeAxis = 0;
    let vertAxis = 0;
    if (this.activeKeys.has('W')) fwdAxis += 1;
    if (this.activeKeys.has('S')) fwdAxis -= 1;
    if (this.activeKeys.has('D')) strafeAxis += 1;
    if (this.activeKeys.has('A')) strafeAxis -= 1;
    if (this.activeKeys.has('E')) vertAxis += 1;
    if (this.activeKeys.has('Q')) vertAxis -= 1;

    const norm = Math.hypot(fwdAxis, strafeAxis, vertAxis);
    const scale = norm > 1e-6 ? speed / Math.max(1, norm) : 0;
    this.smoothFwdSpeed = smoothAxis(
      this.smoothFwdSpeed,
      fwdAxis * scale,
      MOVE_ATTACK_TAU_SEC,
      MOVE_RELEASE_TAU_SEC
    );
    this.smoothStrafeSpeed = smoothAxis(
      this.smoothStrafeSpeed,
      strafeAxis * scale,
      MOVE_ATTACK_TAU_SEC,
      MOVE_RELEASE_TAU_SEC
    );
    this.smoothVertSpeed = smoothAxis(
      this.smoothVertSpeed,
      vertAxis * scale,
      MOVE_ATTACK_TAU_SEC,
      MOVE_RELEASE_TAU_SEC
    );

    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);
    // OpenCV forward = (sin(yaw), 0, cos(yaw)), right = (cos(yaw), 0, -sin(yaw)), up = (0, -1, 0)
    const vx = sy * this.smoothFwdSpeed + cy * this.smoothStrafeSpeed;
    const vy = -this.smoothVertSpeed;
    const vz = cy * this.smoothFwdSpeed - sy * this.smoothStrafeSpeed;

    const movingNow =
      Math.hypot(vx, vy, vz) > 1e-4 || Math.abs(this.smoothVyaw) > 1e-4 || Math.abs(this.smoothVpitch) > 1e-4;
    if (movingNow) {
      this.x += vx * dt;
      this.y += vy * dt;
      this.z += vz * dt;
      this.dirty = true;
      this.wasInMotion = true;
    } else if (this.wasInMotion) {
      // Emit one clean zero-velocity packet right as smoothed motion settles to rest
      this.dirty = true;
      this.wasInMotion = false;
    }

    this.lastMotionStep = {
      forward: THREE.MathUtils.clamp(this.smoothFwdSpeed / Math.max(WALK_SPEED, 1e-3), -1.5, 1.5),
      strafe: THREE.MathUtils.clamp(this.smoothStrafeSpeed / Math.max(WALK_SPEED, 1e-3), -1.5, 1.5),
      dyaw: this.smoothVyaw,
      dpitch: this.smoothVpitch,
    };
  }

  public getVelocities(): ExtrapolatedVelocity {
    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);
    return {
      vx: sy * this.smoothFwdSpeed + cy * this.smoothStrafeSpeed,
      vy: -this.smoothVertSpeed,
      vz: cy * this.smoothFwdSpeed - sy * this.smoothStrafeSpeed,
      vyaw: this.smoothVyaw,
      vpitch: this.smoothVpitch,
    };
  }

  /**
   * Builds the next protocol event (`se3_pose` or `camera_actions`) and records its pose history.
   * Returns `null` while intro calibration is active.
   */
  public buildEventMessage(nextEventId: () => number, nowMs: number): object | null {
    if (this.isCalibrating(nowMs) || this.needsPostCalibSync) return null;

    this.dirty = false;
    const eventId = nextEventId();
    const clientTsMs = Math.round(Date.now());
    this.history.push({ eventId, yaw: this.yaw, pitch: this.pitch, sentMs: nowMs });
    if (this.history.length > 128) {
      this.history.shift();
    }

    if (this.mode === 'se3_pose') {
      const vel = this.getVelocities();
      const poses_c2w: number[][][] = [];
      for (let k = 0; k < 4; k++) {
        // Extrapolate future 4 latents: dt_k = (k + 1) * 0.25 s
        const dtk = (k + 1) * 0.25;
        const pYaw = this.yaw + vel.vyaw * dtk;
        const pPitch = THREE.MathUtils.clamp(this.pitch + vel.vpitch * dtk, -0.8, 0.8);
        poses_c2w.push(
          buildPoseMatrix4x4(
            this.x + vel.vx * dtk,
            this.y + vel.vy * dtk,
            this.z + vel.vz * dtk,
            pYaw,
            pPitch
          )
        );
      }
      // Normalized OpenCV pinhole intrinsics matching 832x464 @ hFOV = 90 deg (vFOV = 58.7 deg)
      const intrinsics: [number, number, number, number] = [0.5, (0.5 * 832) / 464, 0.5, 0.5];
      this.pendingMouseDx = 0;
      this.pendingMouseDy = 0;
      return {
        type: 'event',
        kind: 'se3_pose',
        event_id: eventId,
        payload: {
          poses_c2w,
          intrinsics,
          client_ts_ms: clientTsMs,
        },
      };
    }

    const actions = Array.from(this.activeKeys);
    const dx = this.pendingMouseDx;
    const dy = this.pendingMouseDy;
    this.pendingMouseDx = 0;
    this.pendingMouseDy = 0;
    return {
      type: 'event',
      kind: 'camera_actions',
      event_id: eventId,
      payload: {
        mode: 'state',
        transitions: [{ actions, client_ts_ms: clientTsMs }],
        mouse_dx: Number(dx.toFixed(2)),
        mouse_dy: Number(dy.toFixed(2)),
      },
    };
  }

  /**
   * Computes bounded residual rotation DeltaR = R_ack^T * R_local for Homography latency hiding.
   */
  public computeResidualRotation(
    ackEventId: number,
    framePoseC2W: number[][] | undefined,
    nowMs: number
  ): THREE.Matrix3 {
    if (this.isCalibrating(nowMs)) {
      return new THREE.Matrix3();
    }

    let ackYaw = this.yaw;
    let ackPitch = this.pitch;

    if (ackEventId > 0) {
      for (let i = this.history.length - 1; i >= 0; i--) {
        if (this.history[i].eventId === ackEventId) {
          this.lastAckRttMs = Math.max(0, nowMs - this.history[i].sentMs);
          ackYaw = this.history[i].yaw;
          ackPitch = this.history[i].pitch;
          break;
        }
      }
    }

    // Always prefer the server's actual rendered orientation (`framePoseC2W`) in BOTH se3_pose
    // and camera_actions modes so Homography tracks the true displayed image without chunk-boundary snap-back.
    if (framePoseC2W) {
      const srv = extractPoseFromC2W(framePoseC2W);
      if (srv) {
        ackYaw = srv.yaw;
        ackPitch = srv.pitch;
        // Imperceptibly reconcile any tiny steady-state drift when the player is idle
        if (!this.hasActiveMotion) {
          const driftYaw = Math.atan2(Math.sin(srv.yaw - this.yaw), Math.cos(srv.yaw - this.yaw));
          const driftPitch = srv.pitch - this.pitch;
          this.yaw += driftYaw * 0.04;
          this.pitch = THREE.MathUtils.clamp(this.pitch + driftPitch * 0.04, -0.75, 0.75);
        }
      }
    }

    // Wrap residual yaw into [-pi, pi] and bound gently so rotational lag never tears or jerks the quad
    const maxYawLag = THREE.MathUtils.degToRad(10);
    const maxPitchLag = THREE.MathUtils.degToRad(7);
    const rawDiffYaw = Math.atan2(Math.sin(this.yaw - ackYaw), Math.cos(this.yaw - ackYaw));
    const targetWarpYaw = THREE.MathUtils.clamp(rawDiffYaw, -maxYawLag, maxYawLag);
    const targetWarpPitch = THREE.MathUtils.clamp(this.pitch - ackPitch, -maxPitchLag, maxPitchLag);

    // When live server pose is present, smoothly damp residual changes to eliminate frame-step jitter
    if (framePoseC2W) {
      this.smoothWarpYaw += (targetWarpYaw - this.smoothWarpYaw) * 0.35;
      this.smoothWarpPitch += (targetWarpPitch - this.smoothWarpPitch) * 0.35;
    } else {
      this.smoothWarpYaw = targetWarpYaw;
      this.smoothWarpPitch = targetWarpPitch;
    }

    const rAck = buildRotationC2W(ackYaw, ackPitch);
    const rLocal = buildRotationC2W(ackYaw + this.smoothWarpYaw, ackPitch + this.smoothWarpPitch);
    const rAckT = rAck.clone().transpose();
    return rAckT.multiply(rLocal);
  }
}
