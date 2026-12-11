/**
 * Microphone capture for the browser: getUserMedia, an AudioWorklet tap, resampling to the
 * track's rate and 20 ms frames on an {@link AudioTrack}: `s16le` PCM, or Opus packets encoded
 * with WebCodecs when the session negotiated `audio.opus` and the browser can encode it. Speech detection, echo
 * cancellation against the reply and barge-in run in the runtime; the browser's own echo
 * cancellation stays on by default as a first stage.
 */

import type { AgentConnection, AudioTrack } from "./connection.ts";
import { opusSupported, type PacketEncoder, type WebCodecs, WebCodecsOpusEncoder } from "./opus.ts";
import { Feature, floatToPcm16, ProtocolError, Resampler } from "./protocol.ts";

const TAP = `
class SemaforeTap extends AudioWorkletProcessor {
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch && ch.length) this.port.postMessage(ch.slice(0));
    return true;
  }
}
registerProcessor("semafore-tap", SemaforeTap);
`;

/** Cuts a stream of samples into frames of a fixed length. */
export class Framer {
  readonly size: number;
  #buf: Float32Array;
  #len = 0;

  constructor(size: number) {
    this.size = size;
    this.#buf = new Float32Array(size);
  }

  /** Returns every whole frame completed by `samples`. */
  push(samples: Float32Array): Float32Array[] {
    const out: Float32Array[] = [];
    let i = 0;
    while (i < samples.length) {
      const n = Math.min(this.size - this.#len, samples.length - i);
      this.#buf.set(samples.subarray(i, i + n), this.#len);
      this.#len += n;
      i += n;
      if (this.#len === this.size) {
        out.push(this.#buf.slice());
        this.#len = 0;
      }
    }
    return out;
  }
}

export interface MicrophoneOptions {
  /** Track ID on the session. Default `mic`. */
  trackId?: string;
  /**
   * `opus` (needs `audio.opus` and a WebCodecs Opus encoder), `pcm_s16le`, or `auto`: Opus when
   * both are there, else PCM. Default `auto`.
   */
  codec?: "auto" | "opus" | "pcm_s16le";
  /** Rate sent to the runtime. Default 48 000 Hz for Opus, 16 000 Hz for PCM. */
  sampleRate?: number;
  /** WebCodecs constructors; defaults to the browser's. */
  codecs?: Partial<WebCodecs>;
  /** Frame length in milliseconds. Default 20. */
  frameMs?: number;
  /** Extra `getUserMedia` audio constraints. */
  constraints?: MediaTrackConstraints;
  /** Reuse an existing context (one per page is best: it shares the clock with playback). */
  context?: AudioContext;
  /** Called with every frame sent (float samples at the track's rate), for meters. */
  onFrame?: (frame: Float32Array) => void;
  /** Once when an audio device unexpectedly ends. Explicit close/abort does not notify. */
  onEnded?: () => void;
  /** Cancels opening or live capture, including a permission response arriving after abort. */
  signal?: AbortSignal;
}

/** A live microphone streaming into a session. */
export class Microphone {
  readonly track: AudioTrack;
  readonly context: AudioContext;
  #stream: MediaStream;
  #node: AudioWorkletNode;
  #source: MediaStreamAudioSourceNode;
  #ownsContext: boolean;
  #encoder: PacketEncoder | undefined;
  #muted = false;
  #closed = false;
  #onEnded: (() => void) | undefined;
  #removeAbort: (() => void) | undefined;
  #ended = (): void => {
    if (this.#closed) return;
    const notify = this.#onEnded;
    this.close();
    notify?.();
  };

  private constructor(
    track: AudioTrack,
    context: AudioContext,
    stream: MediaStream,
    node: AudioWorkletNode,
    source: MediaStreamAudioSourceNode,
    ownsContext: boolean,
    onEnded: (() => void) | undefined,
  ) {
    this.track = track;
    this.context = context;
    this.#stream = stream;
    this.#node = node;
    this.#source = source;
    this.#ownsContext = ownsContext;
    this.#onEnded = onEnded;
    for (const track of stream.getAudioTracks()) track.addEventListener("ended", this.#ended);
  }

  /** Asks for the microphone and starts streaming. Call from a user gesture. */
  static async open(conn: AgentConnection, opts: MicrophoneOptions = {}): Promise<Microphone> {
    const abortError = (): DOMException => new DOMException("Microphone opening aborted", "AbortError");
    if (opts.signal?.aborted) throw abortError();
    const opus = await useOpus(conn, opts);
    if (opts.signal?.aborted) throw abortError();
    const rate = opts.sampleRate ?? (opus ? 48_000 : 16_000);
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        ...opts.constraints,
      },
    });
    const ownsContext = opts.context === undefined;
    let context = opts.context;
    let mic: Microphone | undefined;
    let lost = false;
    const ended = (): void => { lost = true; };
    const audioTracks = stream.getAudioTracks();
    for (const track of audioTracks) track.addEventListener("ended", ended);
    const check = (): void => {
      if (opts.signal?.aborted) throw abortError();
      if (lost || audioTracks.length === 0 || audioTracks.some((track) => track.readyState === "ended")) {
        throw new Error("Microphone ended while opening");
      }
    };
    try {
      check();
      context ??= new AudioContext();
      const url = URL.createObjectURL(new Blob([TAP], { type: "text/javascript" }));
      try {
        await context.audioWorklet.addModule(url);
        check();
      } finally {
        URL.revokeObjectURL(url);
      }
      const source = context.createMediaStreamSource(stream);
      const node = new AudioWorkletNode(context, "semafore-tap", { numberOfInputs: 1, numberOfOutputs: 0 });
      const track = conn.openAudio(opts.trackId ?? "mic", {
        sampleRate: rate,
        channels: 1,
        codec: opus ? "opus" : "pcm_s16le",
      });
      mic = new Microphone(track, context, stream, node, source, ownsContext, opts.onEnded);
      const opened = mic;
      if (opts.signal) {
        const signal = opts.signal;
        const abort = (): void => opened.close();
        signal.addEventListener("abort", abort, { once: true });
        opened.#removeAbort = () => signal.removeEventListener("abort", abort);
      }
      const send = opus ? mic.#opusSender(rate, opts.codecs) : (f: Float32Array) => track.sendPcm(floatToPcm16(f));
      const resampler = new Resampler(context.sampleRate, rate);
      const framer = new Framer(Math.round((rate * (opts.frameMs ?? 20)) / 1000));
      node.port.onmessage = (ev: MessageEvent<Float32Array>) => {
        if (opened.#muted || opened.#closed) {
          return;
        }
        for (const frame of framer.push(resampler.process(ev.data))) {
          opts.onFrame?.(frame);
          try {
            send(frame);
          } catch {
            opened.close();
            return;
          }
        }
      };
      source.connect(node);
      if (context.state === "suspended") {
        await context.resume();
      }
      check();
      return mic;
    } catch (e) {
      if (mic) mic.close();
      else {
        for (const t of stream.getTracks()) t.stop();
        if (ownsContext && context) {
          try { await context.close(); } catch { /* preserve the opening error */ }
        }
      }
      throw e;
    } finally {
      for (const track of audioTracks) track.removeEventListener("ended", ended);
    }
  }

  #opusSender(rate: number, codecs: Partial<WebCodecs> | undefined): (frame: Float32Array) => void {
    const encoder = new WebCodecsOpusEncoder(
      (packet) => {
        try {
          this.track.sendPcm(packet);
        } catch {
          this.close();
        }
      },
      { sampleRate: rate, onError: () => this.close() },
      codecs,
    );
    this.#encoder = encoder;
    return (frame) => encoder.encode(frame);
  }

  /** Stops sending audio without closing the track. */
  set muted(value: boolean) {
    this.#muted = value;
  }

  get muted(): boolean {
    return this.#muted;
  }

  /** Releases the microphone and closes the track. */
  close(): void {
    if (this.#closed) return;
    this.#closed = true;
    this.#onEnded = undefined;
    this.#removeAbort?.();
    this.#removeAbort = undefined;
    this.#node.port.onmessage = null;
    try { this.#encoder?.close(); } catch { /* continue capture cleanup */ }
    try { this.#source.disconnect(); } catch { /* already disconnected */ }
    try { this.#node.disconnect(); } catch { /* already disconnected */ }
    for (const t of this.#stream.getTracks()) {
      t.removeEventListener("ended", this.#ended);
      t.stop();
    }
    try {
      this.track.close();
    } catch {
      // The connection is already closed.
    }
    if (this.#ownsContext) {
      void this.context.close().catch(() => {});
    }
  }
}

/** Whether a microphone with these options sends Opus. */
async function useOpus(conn: AgentConnection, opts: MicrophoneOptions): Promise<boolean> {
  const codec = opts.codec ?? "auto";
  if (codec === "pcm_s16le") {
    return false;
  }
  const can =
    conn.has(Feature.audioOpus) &&
    (await opusSupported({ sampleRate: opts.sampleRate ?? 48_000, encode: true }, opts.codecs));
  if (codec === "opus" && !can) {
    throw new ProtocolError("Opus needs audio.opus and a WebCodecs Opus encoder");
  }
  return can;
}
