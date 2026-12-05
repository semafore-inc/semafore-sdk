/**
 * Camera sampling for the browser: getUserMedia video, one still every `1 / sampleHz`
 * seconds, scaled to at most `maxWidth` and encoded as JPEG, sent on a {@link CameraTrack}.
 *
 * The runtime keeps only the newest few stills and shows the newest to a vision model on each
 * turn, so a camera is sampled, never streamed. The default rate is the session's
 * `limits.visual_samples_per_second`.
 */

import type { AgentConnection, CameraTrack } from "./connection.ts";
import type { ImageCodec } from "./protocol.ts";

/** Produces one encoded still, or `null` when no frame is available yet. */
export type StillSource = () => Promise<Uint8Array | null>;

export interface CameraOptions {
  /** Track ID on the session. Default `camera`. */
  trackId?: string;
  /** Stills per second. Default: the session's `visual_samples_per_second` (1). */
  sampleHz?: number;
  /** Widest still in pixels; taller or narrower frames keep their aspect ratio. Default 640. */
  maxWidth?: number;
  /** JPEG quality, 0 to 1. Default 0.7. */
  quality?: number;
  /** Extra `getUserMedia` video constraints. */
  constraints?: MediaTrackConstraints;
  /** Show the camera in this element (for a preview); a hidden one is made otherwise. */
  video?: HTMLVideoElement;
}

/** The still size for a `width` × `height` frame, scaled down to at most `maxWidth`. */
export function scaledSize(width: number, height: number, maxWidth: number): { width: number; height: number } {
  if (width <= 0 || height <= 0) {
    return { width: 0, height: 0 };
  }
  if (width <= maxWidth) {
    return { width, height };
  }
  return { width: maxWidth, height: Math.max(1, Math.round((height * maxWidth) / width)) };
}

/** Samples a {@link StillSource} onto a camera track at a fixed rate. */
export class Camera {
  readonly track: CameraTrack;
  readonly sampleHz: number;
  /** Stills sent so far. */
  sent = 0;
  /** Stills skipped because they were too large or the source had no frame. */
  skipped = 0;
  #source: StillSource;
  #timer: ReturnType<typeof setInterval> | undefined;
  #busy = false;
  #stop: (() => void) | undefined;

  constructor(track: CameraTrack, source: StillSource, sampleHz: number, stop?: () => void) {
    if (!(sampleHz > 0)) {
      throw new RangeError("sampleHz must be positive");
    }
    this.track = track;
    this.#source = source;
    this.sampleHz = sampleHz;
    this.#stop = stop;
  }

  /** Opens the user's camera and starts sampling it (browser only). */
  static async open(conn: AgentConnection, opts: CameraOptions = {}): Promise<Camera> {
    const stream = await navigator.mediaDevices.getUserMedia({ video: opts.constraints ?? true, audio: false });
    const video = opts.video ?? document.createElement("video");
    video.muted = true;
    video.playsInline = true;
    video.srcObject = stream;
    await video.play();
    const source = videoSource(video, opts.maxWidth ?? 640, opts.quality ?? 0.7);
    const track = conn.openCamera(opts.trackId ?? "camera", "jpeg");
    const stop = (): void => {
      for (const t of stream.getTracks()) {
        t.stop();
      }
      video.srcObject = null;
    };
    const camera = new Camera(track, source, opts.sampleHz ?? defaultRate(conn), stop);
    camera.start();
    return camera;
  }

  /** Samples now and then every `1 / sampleHz` seconds. */
  start(): void {
    if (this.#timer !== undefined) {
      return;
    }
    void this.sample();
    this.#timer = setInterval(() => void this.sample(), 1000 / this.sampleHz);
  }

  /** Takes and sends one still unless the previous one is still being encoded. */
  async sample(): Promise<boolean> {
    if (this.#busy || this.track.closed) {
      return false;
    }
    this.#busy = true;
    try {
      const still = await this.#source();
      if (still === null || this.track.closed) {
        this.skipped += 1;
        return false;
      }
      this.track.sendImage(still);
      this.sent += 1;
      return true;
    } catch {
      // Too large for max_image_bytes, or the encoder failed: skip this still.
      this.skipped += 1;
      return false;
    } finally {
      this.#busy = false;
    }
  }

  /** Stops sampling, closes the track and releases the camera. */
  close(): void {
    if (this.#timer !== undefined) {
      clearInterval(this.#timer);
      this.#timer = undefined;
    }
    if (!this.track.closed) {
      this.track.close();
    }
    this.#stop?.();
  }
}

function defaultRate(conn: AgentConnection): number {
  const rate = conn.limits["visual_samples_per_second"];
  return rate !== undefined && rate > 0 ? rate : 1;
}

/** Encodes the current frame of a playing `<video>` (browser only). */
export function videoSource(video: HTMLVideoElement, maxWidth: number, quality: number, codec: ImageCodec = "jpeg"): StillSource {
  const canvas = document.createElement("canvas");
  return async () => {
    const { width, height } = scaledSize(video.videoWidth, video.videoHeight, maxWidth);
    if (width === 0) {
      return null;
    }
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (ctx === null) {
      return null;
    }
    ctx.drawImage(video, 0, 0, width, height);
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, `image/${codec}`, quality));
    return blob === null ? null : new Uint8Array(await blob.arrayBuffer());
  };
}
