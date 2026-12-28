import { decode, encode } from '@msgpack/msgpack';
import type {
  CompositeInputEventMsg,
  ErrorMsg,
  FrameMsg,
  GameStateMsg,
  HealthPayload,
  InitMsg,
  MapUpdateMsg,
  ReadyMsg,
  ServerMsg,
} from '../protocol.ts';

export interface WsCallbacks {
  onStatusChange: (status: string, detail?: string) => void;
  onHealth: (health: HealthPayload | null, error?: string) => void;
  onReady: (msg: ReadyMsg) => void;
  onError: (msg: ErrorMsg) => void;
  onFrame: (msg: FrameMsg) => void;
  onMapUpdate: (msg: MapUpdateMsg) => void;
  onGameState: (msg: GameStateMsg) => void;
}

/**
 * WebSocket + MessagePack client implementing docs/protocol.md (v0.2).
 *
 * Handles HTTP `/health` preflight probing, automatic `init` negotiation (including optional
 * level `session_id` + 16:9 `first_frame` PNG upload), `composite_input` abilities,
 * explicit `error` reporting without deadlocking on `ready`, and monotonic `event_id` allocation.
 */
export class RealtimeWsClient {
  private ws: WebSocket | null = null;
  private wsUrl: string;
  private eventSeq = 0;
  private readonly callbacks: WsCallbacks;
  private sessionId = 'level_01_dusk_ruins';
  private prompt =
    'First-person view moving through an ancient alien sandstone canyon at golden dusk, weathered carved stone pillars with faint cyan energy runes flanking a clear rocky path, photorealistic game footage, no HUD.';
  private firstFrameBytes: Uint8Array | null = null;
  private outputQuality = 76;
  private manualDisconnect = false;
  private reconnectTimerId: number | null = null;
  private reconnectAttempts = 0;

  constructor(initialUrl: string, callbacks: WsCallbacks) {
    this.wsUrl = initialUrl;
    this.callbacks = callbacks;
  }

  public setOutputQuality(q: number): void {
    if (Number.isFinite(q)) {
      this.outputQuality = Math.round(Math.max(50, Math.min(95, q)));
    }
  }

  public get url(): string {
    return this.wsUrl;
  }

  public get isOpen(): boolean {
    return this.ws !== null && this.ws.readyState === WebSocket.OPEN;
  }

  public nextEventId(): number {
    this.eventSeq += 1;
    return this.eventSeq;
  }

  public setPrompt(prompt: string): void {
    const trimmed = prompt.trim();
    if (trimmed.length > 0) {
      this.prompt = trimmed;
    }
  }

  public setLevelConfig(sessionId: string, prompt: string, firstFrameBytes: Uint8Array | null = null): void {
    if (sessionId.trim()) this.sessionId = sessionId.trim();
    if (prompt.trim()) this.prompt = prompt.trim();
    this.firstFrameBytes = firstFrameBytes;
  }

  public sendAbility(ability: string): number {
    const eventId = this.nextEventId();
    const msg: CompositeInputEventMsg = {
      type: 'event',
      kind: 'composite_input',
      event_id: eventId,
      payload: {
        input_types: ['ability'],
        ability,
        client_ts_ms: Date.now(),
      },
    };
    this.sendMsgpack(msg);
    return eventId;
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimerId !== null) {
      window.clearTimeout(this.reconnectTimerId);
      this.reconnectTimerId = null;
    }
  }

  private closeSocketQuietly(): void {
    if (this.ws) {
      const old = this.ws;
      this.ws = null;
      old.onopen = null;
      old.onmessage = null;
      old.onerror = null;
      old.onclose = null;
      if (old.readyState === WebSocket.OPEN || old.readyState === WebSocket.CONNECTING) {
        old.close(1000, 'client reconnect');
      }
    }
  }

  public connect(newUrl?: string): void {
    if (newUrl && newUrl.trim().length > 0) {
      this.wsUrl = newUrl.trim();
    }
    this.clearReconnectTimer();
    this.manualDisconnect = false;
    this.closeSocketQuietly();
    this.probeHealth();

    this.callbacks.onStatusChange('CONNECTING', this.wsUrl);
    const sock = new WebSocket(this.wsUrl);
    sock.binaryType = 'arraybuffer';
    this.ws = sock;

    sock.onopen = () => {
      if (this.ws !== sock) return;
      this.reconnectAttempts = 0;
      this.callbacks.onStatusChange('NEGOTIATING', `Sending v0.2 init (${this.sessionId})`);
      const initMsg: InitMsg = {
        type: 'init',
        session_id: this.sessionId,
        prompt: this.prompt,
        ...(this.firstFrameBytes ? { first_frame: this.firstFrameBytes } : {}),
        size: '832x464',
        fps: 16,
        num_frames: 16,
        num_inference_steps: 4,
        guidance_scale: 1.0,
        realtime_output_format: 'webp',
        output_compression: this.outputQuality,
        enable_3d_map: true,
      };
      sock.send(encode(initMsg));
    };

    sock.onmessage = (ev: MessageEvent) => {
      if (this.ws !== sock || !(ev.data instanceof ArrayBuffer)) return;
      try {
        const msg = decode(new Uint8Array(ev.data)) as ServerMsg;
        switch (msg.type) {
          case 'ready':
            this.callbacks.onStatusChange('STREAMING', `${msg.engine} (${msg.width}x${msg.height})`);
            this.callbacks.onReady(msg);
            break;
          case 'error':
            this.callbacks.onStatusChange('ERROR', `${msg.code}: ${msg.message}`);
            this.callbacks.onError(msg);
            break;
          case 'frame':
            this.callbacks.onFrame(msg);
            break;
          case 'map_update':
            this.callbacks.onMapUpdate(msg);
            break;
          case 'game_state':
            this.callbacks.onGameState(msg);
            break;
          default:
            break;
        }
      } catch (err) {
        console.error('[ws_client] MessagePack decode failed:', err);
      }
    };

    sock.onerror = () => {
      if (this.ws !== sock) return;
      this.callbacks.onStatusChange('SOCKET_ERROR', 'WebSocket transport error');
    };

    sock.onclose = (ev: CloseEvent) => {
      if (this.ws !== sock) return;
      this.ws = null;
      if (!this.manualDisconnect && ev.code !== 1000 && this.reconnectAttempts < 6) {
        const delayMs = Math.min(8000, Math.round(1000 * Math.pow(1.6, this.reconnectAttempts)));
        this.reconnectAttempts += 1;
        this.callbacks.onStatusChange(
          'RECONNECTING',
          `code=${ev.code} · retry #${this.reconnectAttempts} in ${(delayMs / 1000).toFixed(1)}s`
        );
        this.clearReconnectTimer();
        this.reconnectTimerId = window.setTimeout(() => {
          this.reconnectTimerId = null;
          if (!this.manualDisconnect) {
            this.connect();
          }
        }, delayMs);
        return;
      }
      this.callbacks.onStatusChange('CLOSED', `code=${ev.code}`);
    };
  }

  public disconnect(notify = true): void {
    this.manualDisconnect = true;
    this.clearReconnectTimer();
    const hadSocket = this.ws !== null;
    this.closeSocketQuietly();
    if (hadSocket && notify) {
      this.callbacks.onStatusChange('DISCONNECTED');
    }
  }

  public sendMsgpack(payload: object): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(encode(payload));
    }
  }

  public async probeHealth(): Promise<void> {
    const healthUrl = this.wsUrl
      .replace(/^wss?/, (scheme) => (scheme === 'wss' ? 'https' : 'http'))
      .replace(/\/v1\/.*$/, '/health');
    try {
      const resp = await fetch(healthUrl, { cache: 'no-store' });
      if (!resp.ok) {
        this.callbacks.onHealth(null, `HTTP ${resp.status}`);
        return;
      }
      const data = (await resp.json()) as HealthPayload;
      this.callbacks.onHealth(data);
    } catch (err) {
      this.callbacks.onHealth(null, err instanceof Error ? err.message : 'unreachable');
    }
  }
}
