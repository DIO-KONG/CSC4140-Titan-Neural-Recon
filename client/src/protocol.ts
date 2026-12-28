/**
 * WebSocket + MessagePack Wire Contract Types (docs/protocol.md v0.2).
 *
 * Coordinate convention across protocol messages:
 * - World & camera SE(3) transforms (`pose_c2w`, `pose_map_c2w`, `poses_c2w`, `points_xyz`):
 *   Right-handed OpenCV frame (+X right, +Y down, +Z forward).
 */

export type ControlMode = 'se3_pose' | 'camera_actions';
export type LightingMode = 'hybrid' | 'coupled' | 'builtin';
export type CasMode = 'on' | 'split' | 'off';
export type CockpitVariant = 'vanguard' | 'imc_heavy' | 'procedural';

export interface LevelSummary {
  id: string;
  title: string;
  subtitle: string;
  preview: string;
  prompt: string;
}

export interface InitMsg {
  type: 'init';
  session_id: string;
  prompt: string;
  first_frame?: Uint8Array;
  size: string;
  fps: number;
  num_frames: number;
  num_inference_steps: number;
  guidance_scale: number;
  realtime_output_format: 'webp' | 'jpeg';
  output_compression: number;
  enable_3d_map: boolean;
}

export interface CameraActionsEventMsg {
  type: 'event';
  kind: 'camera_actions';
  event_id: number;
  payload: {
    mode: 'state';
    transitions: Array<{ actions: string[]; client_ts_ms: number }>;
    mouse_dx: number;
    mouse_dy: number;
  };
}

export interface SE3PoseEventMsg {
  type: 'event';
  kind: 'se3_pose';
  event_id: number;
  payload: {
    poses_c2w: number[][][];
    intrinsics: [number, number, number, number];
    client_ts_ms: number;
  };
}

export interface CompositeInputEventMsg {
  type: 'event';
  kind: 'composite_input';
  event_id: number;
  payload: {
    input_types: string[];
    ability?: string;
    prompt?: string;
    camera_actions?: string[][];
    client_ts_ms: number;
  };
}

export interface ResetMsg {
  type: 'reset';
  event_id: number;
  reason: string;
}

export interface ReadyMsg {
  type: 'ready';
  engine: string;
  recon_backend?: string;
  source_engine?: string;
  width: number;
  height: number;
  fps: number;
  chunk_frames: number;
  warm: boolean;
  server_ts_ms: number;
}

export interface ErrorMsg {
  type: 'error';
  code: string;
  message: string;
  server_ts_ms: number;
}

export interface FrameTelemetry {
  chunk_gen_ms?: number;
  encode_ms?: number;
  server_ts_ms?: number;
  vram_used_gb?: number;
}

export interface FrameMsg {
  type: 'frame';
  chunk_id: number;
  frame_idx_in_chunk: number;
  frame_id: number;
  format: string;
  image_bytes: Uint8Array;
  pose_c2w?: number[][];
  ack_event_id?: number;
  telemetry?: FrameTelemetry;
}

export interface MapUpdateMsg {
  type: 'map_update';
  chunk_id: number;
  points_xyz: number[][];
  points_rgb: number[][];
  pose_map_c2w: number[][];
  explored_ratio: number;
  nearest_obstacle_dist: number;
  collision_risk: number;
  d_ref: number;
  total_voxels: number;
  consensus_points: number;
  recon_ms: number;
  server_ts_ms: number;
}

export interface GameStateMsg {
  type: 'game_state';
  status: 'playing' | 'won' | 'lost' | string;
  hp: number;
  hp_max?: number;
  score: number;
  artifacts_found: number;
  artifacts_total: number;
  explored_ratio?: number;
  time_remaining_s: number;
  scan_cooldown_s?: number;
  active_event: string;
  vlm_label?: string;
  vlm_confidence?: number;
  stage_idx?: number;
  free_roam?: boolean;
  session_id?: string;
  active_beacon_xyz?: [number, number, number] | null;
  active_beacon_label?: string;
  beacon_distance?: number | null;
  beacon_bearing_rad?: number | null;
  beacon_capture_radius?: number;
  beacon_hint_radius?: number;
  beacon_proximity?: number;
  beacon_in_range?: boolean;
  server_ts_ms?: number;
}

export interface PongMsg {
  type: 'pong';
  client_ts_ms?: number;
  server_ts_ms?: number;
  dropped_ws_frames?: number;
}

export type ServerMsg = ReadyMsg | ErrorMsg | FrameMsg | MapUpdateMsg | GameStateMsg | PongMsg;

export interface HealthPayload {
  status: string;
  error: string | null;
  engine: string;
  source_engine?: string | null;
  recon_backend: string;
  width: number;
  height: number;
  fps: number;
  warm: boolean;
  recon_warm?: boolean;
  vram_used_gb?: number;
  uptime_s?: number;
}
