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
export interface LinkTelemetry {
  wsLinkRttMs: number | null;
  wsPingStallMs: number;
  httpProbeRttMs: number | null;
  frameGapMs: number;
  maxFrameGapMs: number;
  streamMbps: number;
  avgFrameKb: number;
  serverDroppedFrames: number;
}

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

  // Orthogonal link vs. streaming diagnostics (separates pure network RTT from GPU/stream lag)
  private pingIntervalId: number | null = null;
  private pendingPingSentMs: number | null = null;
  private lastWsLinkRttMs: number | null = null;
  private lastHttpProbeRttMs: number | null = null;
  private lastFrameArriveMs: number | null = null;
  private maxFrameGapMs = 0;
  private avgFrameKb = 0;
  private serverDroppedFrames = 0;
  private readonly bwWindow: Array<{ tsMs: number; bytes: number }> = [];

  constructor(initialUrl: string, callbacks: WsCallbacks) {
    this.wsUrl = initialUrl;
    this.callbacks = callbacks;
  }

  public setOutputQuality(q: number): void {
    if (Number.isFinite(q)) {
      this.outputQuality = Math.round(Math.max(50, Math.min(95, q)));
    }
  }

  public resetStreamDiagnostics(): void {
    this.lastFrameArriveMs = null;
    this.maxFrameGapMs = 0;
    this.bwWindow.length = 0;
  }

  public getLinkTelemetry(nowMs: number): LinkTelemetry {
    // Prune rolling 1.5 s throughput window
    const cutoff = nowMs - 1500;
    while (this.bwWindow.length > 0 && this.bwWindow[0].tsMs < cutoff) {
      this.bwWindow.shift();
    }
    let totalBytes = 0;
    for (let i = 0; i < this.bwWindow.length; i++) {
      totalBytes += this.bwWindow[i].bytes;
    }
    const spanSec =
      this.bwWindow.length >= 2
        ? Math.max(0.25, (nowMs - this.bwWindow[0].tsMs) / 1000)
        : 1.5;
    const streamMbps = totalBytes > 0 ? (totalBytes * 8) / (spanSec * 1e6) : 0;

    const liveGapMs = this.lastFrameArriveMs !== null ? Math.max(0, nowMs - this.lastFrameArriveMs) : 0;
    const maxGap = Math.max(this.maxFrameGapMs, liveGapMs);
    const pingStallMs =
      this.pendingPingSentMs !== null ? Math.max(0, nowMs - this.pendingPingSentMs) : 0;

    return {
      wsLinkRttMs: this.lastWsLinkRttMs,
      wsPingStallMs: pingStallMs,
      httpProbeRttMs: this.lastHttpProbeRttMs,
      frameGapMs: liveGapMs,
      maxFrameGapMs: maxGap,
      streamMbps,
      avgFrameKb: this.avgFrameKb,
      serverDroppedFrames: this.serverDroppedFrames,
    };
  }

  private stopPingLoop(): void {
    if (this.pingIntervalId !== null) {
      window.clearInterval(this.pingIntervalId);
      this.pingIntervalId = null;
    }
    this.pendingPingSentMs = null;
  }

  private startPingLoop(): void {
    this.stopPingLoop();
    const sendPing = () => {
      if (!this.isOpen) return;
      // Only send a new ping if the previous pong returned (or after 12s watchdog) so
      // `wsPingStallMs` accurately climbs live during a multi-second TCP freeze!
      const now = performance.now();
      if (this.pendingPingSentMs !== null && now - this.pendingPingSentMs < 12000) {
        return;
      }
      this.pendingPingSentMs = now;
      this.sendMsgpack({ type: 'ping', client_ts_ms: now });
    };
    sendPing();
    this.pingIntervalId = window.setInterval(sendPing, 1000);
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
    this.stopPingLoop();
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
    this.resetStreamDiagnostics();
    this.lastWsLinkRttMs = null;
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
      this.startPingLoop();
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
          case 'frame': {
            const now = performance.now();
            if (this.lastFrameArriveMs !== null) {
              const gap = now - this.lastFrameArriveMs;
              if (gap > this.maxFrameGapMs) this.maxFrameGapMs = gap;
            }
            this.lastFrameArriveMs = now;
            const nBytes = msg.image_bytes ? msg.image_bytes.byteLength : 0;
            if (nBytes > 0) {
              this.bwWindow.push({ tsMs: now, bytes: nBytes });
              const kb = nBytes / 1024;
              this.avgFrameKb = this.avgFrameKb > 0 ? this.avgFrameKb * 0.85 + kb * 0.15 : kb;
            }
            this.callbacks.onFrame(msg);
            break;
          }
          case 'pong': {
            const now = performance.now();
            const sent = typeof msg.client_ts_ms === 'number' ? msg.client_ts_ms : this.pendingPingSentMs;
            if (sent !== null && Number.isFinite(sent)) {
              const rtt = Math.max(0, now - sent);
              this.lastWsLinkRttMs =
                this.lastWsLinkRttMs !== null ? this.lastWsLinkRttMs * 0.5 + rtt * 0.5 : rtt;
            }
            this.pendingPingSentMs = null;
            if (typeof msg.dropped_ws_frames === 'number') {
              this.serverDroppedFrames = msg.dropped_ws_frames;
            }
            break;
          }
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
      this.stopPingLoop();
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
    const t0 = performance.now();
    try {
      const resp = await fetch(healthUrl, { cache: 'no-store' });
      this.lastHttpProbeRttMs = Math.max(0, performance.now() - t0);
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
