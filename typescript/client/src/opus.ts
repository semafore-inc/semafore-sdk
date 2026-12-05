/**
 * Opus through WebCodecs: decoding spoken replies and encoding the microphone.
 *
 * With `audio.opus` negotiated the runtime sends replies as one Opus packet per binary frame,
 * and an input track may carry Opus packets instead of `s16le` PCM (about a tenth of the
 * bandwidth). Browsers do the codec work in `AudioDecoder` / `AudioEncoder`; nothing is bundled.
 * Negotiate `audio.opus` only where {@link opusSupported} says the browser can decode it.
 */

import { ProtocolError } from "./protocol.ts";

/** Decoded mono audio. */
export interface DecodedAudio {
  samples: Float32Array;
  sampleRate: number;
}

/** Decodes packets in order; each promise settles with that packet's audio. */
export interface PacketDecoder {
  decode(packet: Uint8Array): Promise<DecodedAudio>;
  close(): void;
}

/** Encodes float samples at its rate and hands each finished packet to its callback. */
export interface PacketEncoder {
  readonly sampleRate: number;
  encode(samples: Float32Array): void;
  close(): void;
}

/** The WebCodecs constructors used here; defaults to the globals. Tests inject fakes. */
export interface WebCodecs {
  AudioDecoder: typeof AudioDecoder;
  AudioEncoder: typeof AudioEncoder;
  AudioData: typeof AudioData;
  EncodedAudioChunk: typeof EncodedAudioChunk;
}

/** Rates the runtime accepts for Opus tracks. */
export const OPUS_RATES: readonly number[] = [8_000, 12_000, 16_000, 24_000, 48_000];

function globalCodecs(): Partial<WebCodecs> {
  const g = globalThis as Partial<WebCodecs>;
  return {
    ...(g.AudioDecoder && { AudioDecoder: g.AudioDecoder }),
    ...(g.AudioEncoder && { AudioEncoder: g.AudioEncoder }),
    ...(g.AudioData && { AudioData: g.AudioData }),
    ...(g.EncodedAudioChunk && { EncodedAudioChunk: g.EncodedAudioChunk }),
  };
}

/**
 * Whether this browser can decode Opus replies (and, with `encode`, also encode the
 * microphone) at `sampleRate`. Decide whether to ask for `audio.opus` with this.
 */
export async function opusSupported(
  { sampleRate = 48_000, channels = 1, encode = false } = {},
  codecs: Partial<WebCodecs> = globalCodecs(),
): Promise<boolean> {
  try {
    if (codecs.AudioDecoder === undefined || codecs.EncodedAudioChunk === undefined) {
      return false;
    }
    const dec = await codecs.AudioDecoder.isConfigSupported({ codec: "opus", sampleRate, numberOfChannels: channels });
    if (dec.supported !== true) {
      return false;
    }
    if (!encode) {
      return true;
    }
    if (codecs.AudioEncoder === undefined || codecs.AudioData === undefined) {
      return false;
    }
    const enc = await codecs.AudioEncoder.isConfigSupported({ codec: "opus", sampleRate, numberOfChannels: 1 });
    return enc.supported === true;
  } catch {
    return false;
  }
}

function need<K extends keyof WebCodecs>(codecs: Partial<WebCodecs>, key: K): WebCodecs[K] {
  const value = codecs[key];
  if (value === undefined) {
    throw new ProtocolError(`this browser has no WebCodecs ${key}: do not negotiate audio.opus`);
  }
  return value;
}

/** Averages channels into one; plane `i` of `data` is channel `i`. */
function toMono(data: AudioData): Float32Array {
  const frames = data.numberOfFrames;
  const channels = data.numberOfChannels;
  const out = new Float32Array(frames);
  const plane = new Float32Array(frames);
  for (let c = 0; c < channels; c++) {
    data.copyTo(plane, { planeIndex: c, format: "f32-planar" });
    for (let i = 0; i < frames; i++) {
      out[i] = (out[i] ?? 0) + (plane[i] ?? 0) / channels;
    }
  }
  return out;
}

/**
 * An Opus {@link PacketDecoder} over WebCodecs `AudioDecoder`. A decoder emits one output per
 * Opus packet, in order, so outputs are matched to packets first in, first out. After a codec
 * error every pending packet fails and the next packet starts a fresh decoder.
 */
export class WebCodecsOpusDecoder implements PacketDecoder {
  readonly sampleRate: number;
  readonly channels: number;
  #codecs: Partial<WebCodecs>;
  #decoder: AudioDecoder | undefined;
  #pending: Array<{ resolve(a: DecodedAudio): void; reject(e: Error): void }> = [];
  /** Microseconds of the next packet; Opus packets are 2.5-120 ms, so 20 ms steps keep order. */
  #timestamp = 0;

  constructor(sampleRate: number, channels = 1, codecs: Partial<WebCodecs> = globalCodecs()) {
    if (!OPUS_RATES.includes(sampleRate) || (channels !== 1 && channels !== 2)) {
      throw new ProtocolError(`unsupported Opus format ${sampleRate} Hz/${channels} ch`);
    }
    need(codecs, "AudioDecoder");
    need(codecs, "EncodedAudioChunk");
    this.sampleRate = sampleRate;
    this.channels = channels;
    this.#codecs = codecs;
  }

  decode(packet: Uint8Array): Promise<DecodedAudio> {
    const decoder = this.#open();
    return new Promise<DecodedAudio>((resolve, reject) => {
      this.#pending.push({ resolve, reject });
      const Chunk = need(this.#codecs, "EncodedAudioChunk");
      decoder.decode(new Chunk({ type: "key", timestamp: this.#timestamp, data: packet }));
      this.#timestamp += 20_000;
    });
  }

  close(): void {
    this.#fail(new ProtocolError("decoder closed"));
    if (this.#decoder !== undefined && this.#decoder.state !== "closed") {
      this.#decoder.close();
    }
    this.#decoder = undefined;
  }

  #open(): AudioDecoder {
    if (this.#decoder !== undefined && this.#decoder.state === "configured") {
      return this.#decoder;
    }
    const Decoder = need(this.#codecs, "AudioDecoder");
    const decoder = new Decoder({
      output: (data: AudioData) => {
        try {
          this.#pending.shift()?.resolve({ samples: toMono(data), sampleRate: data.sampleRate });
        } finally {
          data.close();
        }
      },
      error: (e: DOMException) => {
        this.#decoder = undefined;
        this.#fail(new ProtocolError(`Opus decode failed: ${e.message}`));
      },
    });
    decoder.configure({ codec: "opus", sampleRate: this.sampleRate, numberOfChannels: this.channels });
    this.#decoder = decoder;
    return decoder;
  }

  #fail(error: Error): void {
    for (const p of this.#pending.splice(0)) {
      p.reject(error);
    }
  }
}

export interface OpusEncoderOptions {
  /** Encoder rate; one the runtime accepts. Default 48 000 Hz. */
  sampleRate?: number;
  /** Packet length in milliseconds. Default 20. */
  frameMs?: number;
  /** Target bitrate in bits per second. Default 32 000 (speech). */
  bitrate?: number;
  /** Called on an encoder error; the encoder then stops. */
  onError?: (error: Error) => void;
}

/**
 * An Opus {@link PacketEncoder} over WebCodecs `AudioEncoder`, tuned for speech: mono, VoIP-like
 * packet lengths, in-band FEC on. Each packet goes to `onPacket` as it is produced.
 */
export class WebCodecsOpusEncoder implements PacketEncoder {
  readonly sampleRate: number;
  #codecs: Partial<WebCodecs>;
  #encoder: AudioEncoder;
  /** Samples encoded so far, for timestamps. */
  #samples = 0;
  #closed = false;

  constructor(
    onPacket: (packet: Uint8Array) => void,
    opts: OpusEncoderOptions = {},
    codecs: Partial<WebCodecs> = globalCodecs(),
  ) {
    this.sampleRate = opts.sampleRate ?? 48_000;
    if (!OPUS_RATES.includes(this.sampleRate)) {
      throw new ProtocolError(`Opus cannot run at ${this.sampleRate} Hz`);
    }
    const Encoder = need(codecs, "AudioEncoder");
    need(codecs, "AudioData");
    this.#codecs = codecs;
    this.#encoder = new Encoder({
      output: (chunk: EncodedAudioChunk) => {
        const packet = new Uint8Array(chunk.byteLength);
        chunk.copyTo(packet);
        if (!this.#closed) {
          onPacket(packet);
        }
      },
      error: (e: DOMException) => {
        this.#closed = true;
        opts.onError?.(new ProtocolError(`Opus encode failed: ${e.message}`));
      },
    });
    this.#encoder.configure({
      codec: "opus",
      sampleRate: this.sampleRate,
      numberOfChannels: 1,
      bitrate: opts.bitrate ?? 32_000,
      opus: { frameDuration: (opts.frameMs ?? 20) * 1000, useinbandfec: true },
    });
  }

  encode(samples: Float32Array): void {
    if (this.#closed || samples.length === 0) {
      return;
    }
    const Data = need(this.#codecs, "AudioData");
    const data = new Data({
      format: "f32",
      sampleRate: this.sampleRate,
      numberOfFrames: samples.length,
      numberOfChannels: 1,
      timestamp: Math.round((this.#samples * 1_000_000) / this.sampleRate),
      data: samples as Float32Array<ArrayBuffer>,
    });
    this.#samples += samples.length;
    try {
      this.#encoder.encode(data);
    } finally {
      data.close();
    }
  }

  /** Emits the packets still buffered (the tail is padded to a whole packet). */
  async flush(): Promise<void> {
    if (!this.#closed) {
      await this.#encoder.flush();
    }
  }

  close(): void {
    this.#closed = true;
    if (this.#encoder.state !== "closed") {
      this.#encoder.close();
    }
  }
}
