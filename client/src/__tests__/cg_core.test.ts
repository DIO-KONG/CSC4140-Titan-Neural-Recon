import * as THREE from 'three';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  CALIBRATION_MS,
  CameraSE3Controller,
  MAX_ROT_RAD_PER_S,
  buildPoseMatrix4x4,
  buildRotationC2W,
  extractPoseFromC2W,
} from '../core/camera_se3.ts';
import { AsyncFramePacer } from '../core/ring_buffer.ts';
import { warpRayHomography } from '../render/background_pass.ts';

describe('SE(3) Camera Kinematics & Latency Residual', () => {
  it('enforces <= 45 deg/s rotation rate clamp and decays mouse residual backlog without drift', () => {
    const ctrl = new CameraSE3Controller();
    ctrl.resetAll(0);
    // Finish calibration and sync to identity pose
    const t0 = CALIBRATION_MS + 100;
    expect(ctrl.syncFromServerPoseIfNeeded(t0, buildPoseMatrix4x4(0, 0, 0, 0, 0))).toBe(true);

    // Inject huge fast mouse swipe (+500 px -> ~0.9 rad raw, clamped to MAX_PENDING_MOUSE_RAD)
    ctrl.accumulateMouse(500, 0, t0);
    const dt = 0.016; // 60 Hz frame
    ctrl.step(dt, t0 + 16);

    const maxAllowedStep = MAX_ROT_RAD_PER_S * dt + 1e-6;
    expect(Math.abs(ctrl.yaw)).toBeLessThanOrEqual(maxAllowedStep);
    expect(ctrl.yaw).toBeGreaterThan(0);

    // After releasing mouse, let 25 frames (~0.4 s) pass: yaw rate must decay rapidly to near zero
    for (let i = 1; i <= 25; i++) {
      ctrl.step(dt, t0 + 16 * (i + 1));
    }
    expect(Math.abs(ctrl.motionRates.dyaw)).toBeLessThan(0.01);
  });

  it('supports J/L keyboard yaw without snapback and builds 4-latent se3_pose extrapolation', () => {
    const ctrl = new CameraSE3Controller();
    ctrl.resetAll(0);
    const t0 = CALIBRATION_MS + 50;
    ctrl.syncFromServerPoseIfNeeded(t0, buildPoseMatrix4x4(1.0, 0.0, 2.0, 0.25, 0.0));
    expect(ctrl.x).toBeCloseTo(1.0, 5);
    expect(ctrl.z).toBeCloseTo(2.0, 5);
    expect(ctrl.yaw).toBeCloseTo(0.25, 5);

    ctrl.handleKeyDown('L');
    ctrl.handleKeyDown('W');
    ctrl.step(0.1, t0 + 100);
    expect(ctrl.yaw).toBeGreaterThan(0.25);

    let seq = 0;
    const msg = ctrl.buildEventMessage(() => ++seq, t0 + 100) as {
      type: string;
      kind: string;
      event_id: number;
      payload: { poses_c2w: number[][][]; intrinsics: number[] };
    };
    expect(msg).not.toBeNull();
    expect(msg.type).toBe('event');
    expect(msg.kind).toBe('se3_pose');
    expect(msg.payload.poses_c2w).toHaveLength(4);
    expect(msg.payload.intrinsics[0]).toBeCloseTo(0.5, 5);

    // Each extrapolated future pose advances further along yaw
    const p0 = extractPoseFromC2W(msg.payload.poses_c2w[0])!;
    const p3 = extractPoseFromC2W(msg.payload.poses_c2w[3])!;
    expect(p3.yaw).toBeGreaterThan(p0.yaw);
  });

  it('suppresses control output during 1.0 s intro calibration and aligns post-sweep pose', () => {
    const ctrl = new CameraSE3Controller();
    ctrl.resetAll(1000);
    expect(ctrl.isCalibrating(1500)).toBe(true);
    expect(ctrl.calibrationRemainingSeconds(1500)).toBeCloseTo(0.5, 3);
    expect(ctrl.buildEventMessage(() => 1, 1500)).toBeNull();

    // Even after calibration window expires, wait for first synced pose_c2w to prevent origin jump
    expect(ctrl.buildEventMessage(() => 1, 2100)).toBeNull();
    const postSweepPose = buildPoseMatrix4x4(0.12, 0.0, 0.35, -0.08, 0.02);
    expect(ctrl.syncFromServerPoseIfNeeded(2100, postSweepPose)).toBe(true);
    expect(ctrl.x).toBeCloseTo(0.12, 5);
    expect(ctrl.yaw).toBeCloseTo(-0.08, 5);
    expect(ctrl.buildEventMessage(() => 1, 2100)).not.toBeNull();
  });

  it('computes exact rotational residual DeltaR = R_ack^T * R_local for Homography warping', () => {
    const ctrl = new CameraSE3Controller();
    ctrl.resetAll(0);
    const t0 = CALIBRATION_MS + 100;
    ctrl.syncFromServerPoseIfNeeded(t0, buildPoseMatrix4x4(0, 0, 0, 0, 0));

    let seq = 0;
    ctrl.buildEventMessage(() => ++seq, t0); // eventId = 1 at yaw=0
    ctrl.handleKeyDown('L');
    ctrl.step(0.1, t0 + 100); // positive yaw turn
    const deltaR = ctrl.computeResidualRotation(1, undefined, t0 + 100);
    expect(ctrl.ackRttMs).toBeCloseTo(100, 1);

    // Forward ray (0,0,1) rotated by positive yaw around OpenCV +Y maps x > 0
    const ray = new THREE.Vector3(0, 0, 1).applyMatrix3(deltaR);
    expect(ray.x).toBeGreaterThan(0.01);
    expect(ray.z).toBeGreaterThan(0.95);
  });

  it('applies C^1 smooth velocity ramp-up, crisp release decay, and coupled turn-translation damping', () => {
    const ctrl = new CameraSE3Controller();
    ctrl.resetAll(0);
    const t0 = CALIBRATION_MS + 50;
    ctrl.syncFromServerPoseIfNeeded(t0, buildPoseMatrix4x4(0, 0, 0, 0, 0));

    // Hold W: velocity ramps smoothly from 0 (never jumping immediately to full WALK_SPEED on frame 1)
    ctrl.handleKeyDown('W');
    ctrl.step(0.016, t0 + 16);
    const v1 = ctrl.getVelocities().vz;
    expect(v1).toBeGreaterThan(0);
    expect(v1).toBeLessThan(0.2);

    // After 1.2s of holding W, converges smoothly toward WALK_SPEED (~0.88)
    for (let i = 2; i <= 75; i++) {
      ctrl.step(0.016, t0 + 16 * i);
    }
    const vSteady = ctrl.getVelocities().vz;
    expect(vSteady).toBeGreaterThan(0.8);

    // Engaging full turn ('L') tapers forward speed below straight-line cruise
    ctrl.handleKeyDown('L');
    for (let i = 76; i <= 140; i++) {
      ctrl.step(0.016, t0 + 16 * i);
    }
    const vTurning = Math.hypot(ctrl.getVelocities().vx, ctrl.getVelocities().vz);
    expect(vTurning).toBeLessThan(vSteady * 0.8);

    // Releasing all keys decays motion smoothly to rest and clears hasActiveMotion
    ctrl.handleKeyUp('W');
    ctrl.handleKeyUp('L');
    for (let i = 141; i <= 260; i++) {
      ctrl.step(0.016, t0 + 16 * i);
    }
    expect(Math.hypot(ctrl.getVelocities().vx, ctrl.getVelocities().vz)).toBeLessThan(0.01);
    expect(Math.abs(ctrl.getVelocities().vyaw)).toBeLessThan(0.01);
  });

  it('preserves normal 80px mouse flicks without forced deletion and anchors Homography to server framePoseC2W in se3_pose mode', () => {
    const ctrl = new CameraSE3Controller();
    ctrl.resetAll(0);
    const t0 = CALIBRATION_MS + 50;
    ctrl.syncFromServerPoseIfNeeded(t0, buildPoseMatrix4x4(0, 0, 0, 0, 0));

    // Normal 80px mouse flick -> 80 * 0.0016 = 0.128 rad (~7.3 deg) must be preserved almost 100%
    ctrl.accumulateMouse(80, 0, t0);
    for (let i = 1; i <= 35; i++) {
      ctrl.step(0.016, t0 + 16 * i);
    }
    expect(ctrl.yaw).toBeGreaterThan(0.115);
    expect(ctrl.yaw).toBeLessThan(0.14);

    // Emit se3_pose event at yaw ~= 0.128 rad, then receive a frame whose server pose is only partway (0.04 rad):
    // Homography MUST track the true server framePoseC2W (positive residual ~0.088 rad) instead of snapping to 0!
    let seq = 0;
    ctrl.buildEventMessage(() => ++seq, t0 + 600);
    const serverPartwayPose = buildPoseMatrix4x4(0, 0, 0, 0.04, 0);
    const deltaR = ctrl.computeResidualRotation(1, serverPartwayPose, t0 + 700);
    const ray = new THREE.Vector3(0, 0, 1).applyMatrix3(deltaR);
    expect(ray.x).toBeGreaterThan(0.02); // Positive forward residual (no snap-back to 0!)
  });
});

describe('Fragment-Shader Ray Homography & OpenCV-to-OpenGL Basis Change', () => {
  it('preserves center pixel under identity DeltaR and shifts source U correctly under yaw', () => {
    const id = new THREE.Matrix3();
    const center = warpRayHomography(0.5, 0.5, id);
    expect(center.u).toBeCloseTo(0.5, 6);
    expect(center.v).toBeCloseTo(0.5, 6);
    expect(center.z).toBeCloseTo(1.0, 6);

    // Turning right (+10 deg yaw) means local center ray looks into right side (u > 0.5) of old ack frame
    const yawRight = buildRotationC2W(THREE.MathUtils.degToRad(10), 0);
    const shifted = warpRayHomography(0.5, 0.5, yawRight);
    expect(shifted.u).toBeGreaterThan(0.58);
    expect(shifted.v).toBeCloseTo(0.5, 6);
    expect(Number.isFinite(shifted.u)).toBe(true);
  });

  it('preserves right-handedness (det = +1) under B = diag(1, -1, -1) OpenCV->Three.js conversion', () => {
    const basis = new THREE.Matrix4().makeScale(1, -1, -1);
    expect(basis.determinant()).toBeCloseTo(1.0, 6);

    const cvFwd = new THREE.Vector3(0, 0, 1).applyMatrix4(basis);
    const cvUp = new THREE.Vector3(0, -1, 0).applyMatrix4(basis);
    expect(cvFwd.z).toBeCloseTo(-1, 6); // OpenCV +Z -> Three.js -Z
    expect(cvUp.y).toBeCloseTo(1, 6); // OpenCV -Y -> Three.js +Y
  });
});

describe('AsyncFramePacer Ring Buffer & Epoch Safety', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('enforces max capacity (evicting oldest) and discards stale decodes across clear() epochs', async () => {
    const closed: number[] = [];
    let nextId = 0;
    const pendingResolvers: Array<() => void> = [];

    vi.stubGlobal('createImageBitmap', () => {
      const id = ++nextId;
      return new Promise<ImageBitmap>((resolve) => {
        pendingResolvers.push(() =>
          resolve({
            width: 832,
            height: 464,
            close: () => {
              closed.push(id);
            },
          } as unknown as ImageBitmap)
        );
      });
    });

    const pacer = new AsyncFramePacer(16, 3);
    const dummyTex = new THREE.Texture();

    // Enqueue 5 frames into a capacity-3 ring buffer
    for (let i = 1; i <= 5; i++) {
      pacer.enqueueEncoded({
        imageBytes: new Uint8Array([1, 2, 3, i]),
        format: 'webp',
        frameId: i,
        ackEventId: i,
      });
    }
    // Drain promise chain one-by-one since decodeChain serializes decodes
    for (let k = 0; k < 5; k++) {
      await Promise.resolve();
      await Promise.resolve();
      const res = pendingResolvers.shift();
      res?.();
      await Promise.resolve();
      await Promise.resolve();
    }

    expect(pacer.bufferDepth).toBe(3);
    expect(closed).toEqual([1, 2]); // Oldest 2 evicted and closed

    // Step renders frame 3
    const first = pacer.step(100, dummyTex);
    expect(first.swapped).toBe(true);
    expect(pacer.activeFrameId).toBe(3);
    expect(pacer.hasDisplayedFrame).toBe(true);

    // Enqueue frame 6, then call clear() before its decode finishes -> must discard stale bitmap
    pacer.enqueueEncoded({
      imageBytes: new Uint8Array([9, 9, 9]),
      format: 'webp',
      frameId: 6,
      ackEventId: 6,
    });
    await Promise.resolve();
    pacer.clear();
    expect(pacer.bufferDepth).toBe(0);
    expect(pacer.hasDisplayedFrame).toBe(false);

    // Resolve any pending decode after clear(): must NOT enter queue
    while (pendingResolvers.length > 0) {
      pendingResolvers.shift()?.();
      await Promise.resolve();
      await Promise.resolve();
    }
    expect(pacer.bufferDepth).toBe(0);
  });
});
