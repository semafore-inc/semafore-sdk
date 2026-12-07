/** Drawing world-model frames (`world.stream`) onto a canvas. */

import { ProtocolError, type WorldFrame, type WorldOutputFormat } from "./protocol.ts";

const MIME = { jpeg: "image/jpeg", png: "image/png", webp: "image/webp" } as const;

/** Expands packed RGB (3 bytes per pixel) into RGBA for `ImageData`. */
export function rgb24ToRgba(rgb: Uint8Array, width: number, height: number): Uint8ClampedArray<ArrayBuffer> {
  const pixels = width * height;
  if (rgb.length !== pixels * 3) {
    throw new ProtocolError(`rgb24 frame of ${rgb.length} bytes is not ${width}x${height}`);
  }
  const out = new Uint8ClampedArray(pixels * 4);
  for (let i = 0, j = 0; i < pixels; i += 1, j += 3) {
    const o = i * 4;
    out[o] = rgb[j] ?? 0;
    out[o + 1] = rgb[j + 1] ?? 0;
    out[o + 2] = rgb[j + 2] ?? 0;
    out[o + 3] = 255;
  }
  return out;
}

/**
 * Draws frames as they arrive, never queueing: when a frame arrives while the previous image
 * is still decoding, only the newest waits, and older ones are skipped (the stream's seq gaps
 * already show drops; drawing late frames would only add delay).
 */
export class WorldView {
  readonly format: WorldOutputFormat;
  /** Frames drawn and frames skipped because a newer one was waiting. */
  drawn = 0;
  skipped = 0;
  #ctx: CanvasRenderingContext2D;
  #busy = false;
  #pending: WorldFrame | undefined;

  constructor(canvas: HTMLCanvasElement, format: WorldOutputFormat) {
    const ctx = canvas.getContext("2d");
    if (ctx === null) {
      throw new ProtocolError("no 2D canvas context");
    }
    canvas.width = format.width;
    canvas.height = format.height;
    this.#ctx = ctx;
    this.format = format;
  }

  /** Hand every frame here, for example as the connection's `onWorldFrame`. */
  show(frame: WorldFrame): void {
    if (this.#busy) {
      if (this.#pending !== undefined) {
        this.skipped += 1;
      }
      this.#pending = frame;
      return;
    }
    void this.#draw(frame);
  }

  async #draw(frame: WorldFrame): Promise<void> {
    this.#busy = true;
    try {
      const { codec, width, height } = this.format;
      if (codec === "rgb24") {
        this.#ctx.putImageData(new ImageData(rgb24ToRgba(frame.data, width, height), width, height), 0, 0);
      } else {
        const blob = new Blob([frame.data as Uint8Array<ArrayBuffer>], { type: MIME[codec] });
        const bitmap = await createImageBitmap(blob);
        this.#ctx.drawImage(bitmap, 0, 0, width, height);
        bitmap.close();
      }
      this.drawn += 1;
    } finally {
      this.#busy = false;
      const next = this.#pending;
      this.#pending = undefined;
      if (next !== undefined) {
        void this.#draw(next);
      }
    }
  }
}
