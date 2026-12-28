import * as THREE from 'three';

/**
 * Queued frame metadata paired with its decoded GPU-ready ImageBitmap.
 */
export interface PacedFrameItem {
  bitmap: ImageBitmap;
  frameId: number;
  ackEventId: number;
  poseC2W?: number[][];
  chunkGenMs: number;
  encodeMs: number;
}

/**
 * Asynchronous Ordered Frame Ring Buffer & 16 Hz Pacer.
 *
 * Architecture & Invariants:
 * 1. Producer-consumer decoupling: WebSocket frames arrive in bursts (chunks of 16 frames)
 *    from cloud inference; the 60 Hz Three.js render loop NEVER awaits network or decode I/O.
 * 2. Strict decode ordering: `createImageBitmap(blob)` is serialized through an internal
 *    promise chain and tagged with a monotonically increasing `epoch` token so resets/disconnects
 *    cannot leak stale decoded bitmaps or reorder frames.
 * 3. Chunk-burst absorption without multi-chunk lag: `LingBot-World` (`chunk_size = 4`) emits
 *    16 frames in a ~80 ms burst every ~800 ms. Buffer capacity defaults to `18` frames (1 full
 *    chunk + 2-frame jitter cushion) so frames 1..16 play out smoothly across the 800 ms DiT
 *    denoising window instead of starving/freezing after 2 frames, while overflow still evicts
 *    oldest bitmaps so latency never accumulates across chunks.
 * 4. Chunk-aware adaptive pacing: When real `chunkGenMs` telemetry is available, ideal frame
 *    interval tracks `chunkGenMs / 16` (e.g. ~50 ms @ 800 ms/chunk = 20 Hz), trims gently
 *    (0.80x) when queue >= 15, and cushions the final 2 frames (1.12x) to bridge burst jitter.
 * 5. Safe GPU lifetime: `displayedBitmap.close()` is invoked ONLY after the replacement bitmap
 *    is bound to `streamTexture`, preventing `texSubImage2D: source data detached` errors.
 */
export class AsyncFramePacer {
  private readonly queue: PacedFrameItem[] = [];
  private readonly maxSize: number;
  private targetFps: number;
  private decodeChain: Promise<void> = Promise.resolve();
  private epoch = 0;

  private displayedBitmap: ImageBitmap | null = null;
  private currentFrameId = -1;
  private currentAckEventId = 0;
  private currentPoseC2W: number[][] | undefined;
  private lastDrawMs = 0;

  private neuralCount = 0;
  private neuralTimerMs = performance.now();
  private measuredNeuralFps = 0;
  private latestChunkGenMs = 0;

  constructor(targetFps = 16, maxSize = 18) {
    this.targetFps = Math.max(1, targetFps);
    this.maxSize = Math.max(2, maxSize);
  }

  public get bufferDepth(): number {
    return this.queue.length;
  }

  public get capacity(): number {
    return this.maxSize;
  }

  public get neuralFps(): number {
    return this.measuredNeuralFps;
  }

  public get chunkGenMs(): number {
    return this.latestChunkGenMs;
  }

  public get activeAckEventId(): number {
    return this.currentAckEventId;
  }

  public get activePoseC2W(): number[][] | undefined {
    return this.currentPoseC2W;
  }

  public get activeFrameId(): number {
    return this.currentFrameId;
  }

  public get hasDisplayedFrame(): boolean {
    return this.displayedBitmap !== null;
  }

  public setTargetFps(fps: number): void {
    if (Number.isFinite(fps) && fps >= 1) {
      this.targetFps = Math.min(60, fps);
    }
  }

  public enqueueEncoded(params: {
    imageBytes: Uint8Array;
    format: string;
    frameId: number;
    ackEventId: number;
    poseC2W?: number[][];
    chunkGenMs?: number;
    encodeMs?: number;
  }): void {
    const { imageBytes, format, frameId, ackEventId, poseC2W, chunkGenMs = 0, encodeMs = 0 } = params;
    if (!imageBytes || imageBytes.byteLength === 0) return;

    const myEpoch = this.epoch;
    const fmt = format.toLowerCase();
    const mime = fmt === 'jpg' || fmt === 'jpeg' ? 'image/jpeg' : 'image/webp';
    // Copy view into a standalone ArrayBuffer so Blob creation never fails on SharedArrayBuffer types
    const bytesCopy = new Uint8Array(imageBytes.byteLength);
    bytesCopy.set(imageBytes);
    const blob = new Blob([bytesCopy], { type: mime });

    this.decodeChain = this.decodeChain
      .then(async () => {
        if (myEpoch !== this.epoch) return;
        const bitmap = await createImageBitmap(blob);
        if (myEpoch !== this.epoch) {
          bitmap.close();
          return;
        }
        while (this.queue.length >= this.maxSize) {
          const dropped = this.queue.shift();
          dropped?.bitmap.close();
        }
        this.queue.push({
          bitmap,
          frameId,
          ackEventId,
          poseC2W,
          chunkGenMs,
          encodeMs,
        });
      })
      .catch((err) => {
        console.warn('[ring_buffer] ImageBitmap decode failed:', err);
      });
  }

  /**
   * Called every render tick (~60 Hz). Swaps the next paced frame into `texture` if due.
   * Returns `{ swapped, displayedItem }` so callers know when a new AI frame took effect.
   */
  public step(
    nowMs: number,
    texture: THREE.Texture
  ): { swapped: boolean; ackEventId: number; poseC2W?: number[][]; bitmap: ImageBitmap | null } {
    if (nowMs - this.neuralTimerMs >= 1000) {
      this.measuredNeuralFps = this.neuralCount;
      this.neuralCount = 0;
      this.neuralTimerMs = nowMs;
    }

    const baseIntervalMs = 1000 / this.targetFps;
    let intervalMs = baseIntervalMs;
    if (this.latestChunkGenMs >= 200) {
      // Chunked neural stream (16 frames/chunk): pace evenly across the actual chunk compute window
      const idealMs = Math.max(
        baseIntervalMs * 0.72,
        Math.min(baseIntervalMs * 1.15, this.latestChunkGenMs / 16)
      );
      if (this.queue.length >= 15) {
        intervalMs = idealMs * 0.8;
      } else if (this.queue.length <= 2) {
        intervalMs = idealMs * 1.12;
      } else {
        intervalMs = idealMs;
      }
    } else if (this.queue.length >= 4) {
      intervalMs = baseIntervalMs * 0.82;
    }

    if (this.queue.length > 0 && (this.displayedBitmap === null || nowMs - this.lastDrawMs >= intervalMs)) {
      const next = this.queue.shift()!;
      this.lastDrawMs = nowMs;

      const prevBitmap = this.displayedBitmap;
      this.displayedBitmap = next.bitmap;
      texture.image = next.bitmap;
      texture.needsUpdate = true;

      if (prevBitmap) {
        prevBitmap.close();
      }

      this.currentFrameId = next.frameId;
      this.currentAckEventId = next.ackEventId;
      this.currentPoseC2W = next.poseC2W;
      if (next.chunkGenMs > 0) {
        this.latestChunkGenMs = next.chunkGenMs;
      }
      this.neuralCount += 1;

      return {
        swapped: true,
        ackEventId: next.ackEventId,
        poseC2W: next.poseC2W,
        bitmap: next.bitmap,
      };
    }

    return {
      swapped: false,
      ackEventId: this.currentAckEventId,
      poseC2W: this.currentPoseC2W,
      bitmap: this.displayedBitmap,
    };
  }

  public clear(): void {
    this.epoch += 1;
    while (this.queue.length > 0) {
      const item = this.queue.shift();
      item?.bitmap.close();
    }
    if (this.displayedBitmap) {
      this.displayedBitmap.close();
      this.displayedBitmap = null;
    }
    this.currentFrameId = -1;
    this.currentAckEventId = 0;
    this.currentPoseC2W = undefined;
    this.lastDrawMs = 0;
  }
}
