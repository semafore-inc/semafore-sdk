/**
 * Plays spoken replies and reports what was heard.
 *
 * Audio of one generation is scheduled back to back. When a chunk's last frame has finished
 * playing, the played prefix is acknowledged with `playback.ack`, so an interrupted reply is
 * kept in the agent's history only up to what the user actually heard. On
 * `output.invalidated` (barge-in, `interrupt()`, a newer turn) the old generation stops at once.
 * Opus replies (`audio.opus`) are decoded with WebCodecs, in order, before they are scheduled.
 */

import type { AgentConnection, Frame } from "./connection.ts";
import { type PacketDecoder, type WebCodecs, WebCodecsOpusDecoder } from "./opus.ts";
import { Feature, type OutputAudio, pcm16ToFloat, ProtocolError } from "./protocol.ts";

/** Where audio goes. The browser implementation wraps an `AudioContext`. */
export interface AudioSink {
  /** Current playout clock, in seconds. */
  readonly currentTime: number;
  /** Plays mono samples starting at `at` (sink clock); returns a handle that stops them. */
  play(samples: Float32Array, sampleRate: number, at: number): { stop(): void };
}

/** Called with acknowledged ranges; tests and custom transports can observe them. */
export type AckSink = (outputId: string, generation: number, start: number, end: number) => void;

interface Pending {
  chunkSeq: number;
  endsAt: number;
}

interface GenerationState {
  outputId: string | undefined;
  /** Playout time where the next frame starts. */
  cursor: number;
  /** Chunks whose last frame has been scheduled, in order, with their end time. */
  complete: Pending[];
  /** Last chunk acknowledged. */
  acked: number;
  sources: Array<{ stop(): void }>;
}

export interface PlayerOptions {
  /** Extra delay before the first frame of a reply, to absorb network jitter. Default 0.06 s. */
  leadSeconds?: number;
  /** Decodes compressed reply audio; without one, frames are `s16le` PCM. */
  decoder?: PacketDecoder;
  /** Called when a packet cannot be decoded; its frame then plays as silence of no length. */
  onError?: (error: Error) => void;
  /** WebCodecs constructors for {@link ReplyPlayer.for}; defaults to the browser's. */
  codecs?: Partial<WebCodecs>;
}

/** Plays `output.audio` frames from a connection that negotiated `audio.output`. */
export class ReplyPlayer {
  #sink: AudioSink;
  #ack: AckSink | undefined;
  #sampleRate: number;
  #lead: number;
  #decoder: PacketDecoder | undefined;
  #onError: ((error: Error) => void) | undefined;
  /** Decoded frames are scheduled in arrival order along this chain. */
  #chain: Promise<void> = Promise.resolve();
  #generations = new Map<number, GenerationState>();
  /** Generations below this are closed: their audio is dropped. */
  #floor = 0;

  constructor(sink: AudioSink, sampleRate: number, ack?: AckSink, opts: PlayerOptions = {}) {
    if (!(sampleRate > 0)) {
      throw new ProtocolError("sample rate must be positive");
    }
    this.#sink = sink;
    this.#sampleRate = sampleRate;
    this.#ack = ack;
    this.#lead = opts.leadSeconds ?? 0.06;
    this.#decoder = opts.decoder;
    this.#onError = opts.onError;
  }

  /** A player for `conn` that acknowledges playout when the session negotiated it. */
  static for(conn: AgentConnection, sink: AudioSink, opts: PlayerOptions = {}): ReplyPlayer {
    const format = conn.audioOutput;
    if (format === undefined) {
      throw new ProtocolError("the session did not negotiate audio.output");
    }
    let decoder = opts.decoder;
    if (format.codec === "opus") {
      decoder ??= new WebCodecsOpusDecoder(format.sample_rate, format.channels, opts.codecs);
    } else if (format.channels !== 1) {
      throw new ProtocolError(`unsupported reply audio ${format.codec}/${format.channels} ch`);
    }
    const ack = conn.has(Feature.playbackAck)
      ? (id: string, g: number, s: number, e: number) => conn.ackPlayed(id, g, s, e)
      : undefined;
    return new ReplyPlayer(sink, format.sample_rate, ack, { ...opts, ...(decoder && { decoder }) });
  }

  /** Feeds any frame; returns true when the player used it. Call {@link tick} regularly. */
  handle(frame: Frame): boolean {
    switch (frame.type) {
      case "output.audio":
        this.#receive(frame.payload);
        return true;
      case "output.delta":
        this.#state(frame.payload.generation).outputId ??= frame.payload.output_id;
        return true;
      case "output.invalidated":
        this.stopBelow(frame.payload.next_generation);
        return true;
      default:
        return false;
    }
  }

  /** Stops and forgets every generation below `generation`. */
  stopBelow(generation: number): void {
    this.#floor = Math.max(this.#floor, generation);
    for (const [g, state] of this.#generations) {
      if (g < generation) {
        for (const s of state.sources) {
          s.stop();
        }
        this.#generations.delete(g);
      }
    }
  }

  /** Acknowledges chunks that have finished playing. */
  tick(): void {
    const now = this.#sink.currentTime;
    for (const [g, state] of this.#generations) {
      if (state.outputId === undefined) {
        continue; // Keep finished chunks until the output's ID arrives on `output.delta`.
      }
      let end = state.acked;
      while (state.complete.length > 0 && (state.complete[0]?.endsAt ?? Infinity) <= now) {
        end = state.complete.shift()?.chunkSeq ?? end;
      }
      if (end > state.acked && state.outputId !== undefined) {
        this.#ack?.(state.outputId, g, state.acked + 1, end);
        state.acked = end;
      }
    }
  }

  /** Settles once every frame handled so far has been decoded and scheduled. */
  settled(): Promise<void> {
    return this.#chain;
  }

  /** Stops everything and releases the decoder. */
  close(): void {
    this.stopBelow(Number.MAX_SAFE_INTEGER);
    this.#decoder?.close();
  }

  /** Seconds of reply audio scheduled but not yet played. */
  get buffered(): number {
    let latest = 0;
    for (const s of this.#generations.values()) {
      latest = Math.max(latest, s.cursor);
    }
    return Math.max(0, latest - this.#sink.currentTime);
  }

  #state(generation: number): GenerationState {
    let state = this.#generations.get(generation);
    if (state === undefined) {
      state = { outputId: undefined, cursor: 0, complete: [], acked: 0, sources: [] };
      this.#generations.set(generation, state);
    }
    return state;
  }

  #receive(frame: OutputAudio): void {
    const decoder = this.#decoder;
    if (decoder === undefined) {
      this.#audio(frame, frame.data.length > 0 ? pcm16ToFloat(frame.data) : new Float32Array(0), this.#sampleRate);
      return;
    }
    // Start decoding at once (the decoder keeps order); schedule in arrival order.
    const decoded =
      frame.data.length > 0 && frame.generation >= this.#floor
        ? decoder.decode(frame.data).catch((e: unknown) => {
            this.#onError?.(e instanceof Error ? e : new Error(String(e)));
            return undefined;
          })
        : Promise.resolve(undefined);
    this.#chain = this.#chain.then(async () => {
      const audio = await decoded;
      this.#audio(frame, audio?.samples ?? new Float32Array(0), audio?.sampleRate ?? this.#sampleRate);
    });
  }

  #audio(frame: OutputAudio, samples: Float32Array, sampleRate: number): void {
    if (frame.generation < this.#floor) {
      return;
    }
    // A newer generation replaces older ones even if its invalidation has not arrived yet.
    this.stopBelow(frame.generation);
    const state = this.#state(frame.generation);
    const now = this.#sink.currentTime;
    if (state.cursor < now) {
      state.cursor = now + this.#lead;
    }
    if (samples.length > 0) {
      state.sources.push(this.#sink.play(samples, sampleRate, state.cursor));
      state.cursor += samples.length / sampleRate;
    }
    if (frame.last) {
      state.complete.push({ chunkSeq: frame.chunkSeq, endsAt: state.cursor });
    }
  }
}

/** An {@link AudioSink} over a Web Audio `AudioContext`. */
export function webAudioSink(ctx: BaseAudioContext, destination: AudioNode = ctx.destination): AudioSink {
  return {
    get currentTime() {
      return ctx.currentTime;
    },
    play(samples, sampleRate, at) {
      const buffer = ctx.createBuffer(1, samples.length, sampleRate);
      buffer.copyToChannel(samples as Float32Array<ArrayBuffer>, 0);
      const src = ctx.createBufferSource();
      src.buffer = buffer;
      src.connect(destination);
      src.start(at);
      return {
        stop() {
          try {
            src.stop();
          } catch {
            // Already stopped.
          }
          src.disconnect();
        },
      };
    },
  };
}
