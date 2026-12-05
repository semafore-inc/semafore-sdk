/**
 * Client-side latency measurement for voice + vision sessions.
 *
 * Every time is taken on the page's clock when the page sees the event, so the figures include
 * the network both ways and the browser's own scheduling: what a user would notice, not what
 * the runtime alone spends.
 *
 * | Metric | From | To |
 * |---|---|---|
 * | `interrupt_to_invalidation` | `interrupt()` sent | `output.invalidated` (`user_interrupt`) |
 * | `barge_in_to_invalidation` | local speech onset while a reply is audible | `output.invalidated` (`barge_in`) |
 * | `barge_in_to_next_output` | that `output.invalidated` | first output of a newer generation |
 * | `speech_end_to_first_audio` | `input.speech` `ended` received | first reply audio after it |
 * | `typed_to_first_output` | typed turn sent | first `output.delta` of the reply |
 * | `typed_to_first_audio` | typed turn sent | first reply audio |
 *
 * `input.speech ended` is sent once the runtime's end-of-turn silence has passed (600 ms by
 * default), so a user waits that long plus `speech_end_to_first_audio`.
 */

import type { Frame } from "./connection.ts";

export const METRICS = [
  "interrupt_to_invalidation",
  "barge_in_to_invalidation",
  "barge_in_to_next_output",
  "speech_end_to_first_audio",
  "typed_to_first_output",
  "typed_to_first_audio",
] as const;

export type Metric = (typeof METRICS)[number];

export interface LatencySummary {
  count: number;
  p50: number | null;
  p95: number | null;
  max: number | null;
}

/** Nearest-rank percentile of `values` (milliseconds), or `null` when empty. */
export function percentile(values: readonly number[], p: number): number | null {
  if (values.length === 0) {
    return null;
  }
  const sorted = [...values].sort((a, b) => a - b);
  const rank = Math.max(1, Math.ceil((p / 100) * sorted.length));
  return sorted[Math.min(rank, sorted.length) - 1] ?? null;
}

/** Waits for the first output of a generation newer than `after`. */
interface Waiting {
  since: number;
  after: number;
}

export class LatencyMeter {
  #now: () => number;
  #samples = new Map<Metric, number[]>(METRICS.map((m) => [m, []]));
  #generation = 0;
  #interrupt: number | undefined;
  #onset: number | undefined;
  #afterBargeIn: Waiting | undefined;
  #afterSpeech: Waiting | undefined;
  #typedText: Waiting | undefined;
  #typedAudio: Waiting | undefined;

  constructor(now: () => number = () => performance.now()) {
    this.#now = now;
  }

  /** The user started speaking (local detection). Counts only while a reply is audible. */
  speechOnset(replyAudible: boolean): void {
    if (replyAudible && this.#onset === undefined) {
      this.#onset = this.#now();
    }
  }

  /** `interrupt()` was just sent. */
  interruptSent(): void {
    this.#interrupt = this.#now();
  }

  /** A typed turn was just sent. */
  turnSent(): void {
    const w = { since: this.#now(), after: this.#generation };
    this.#typedText = w;
    this.#typedAudio = { ...w };
  }

  /** Feeds every frame from the connection, as it arrives. */
  observe(frame: Frame): void {
    const at = this.#now();
    switch (frame.type) {
      case "output.invalidated": {
        const { reason, next_generation } = frame.payload;
        this.#generation = Math.max(this.#generation, next_generation - 1);
        if (reason === "user_interrupt" && this.#interrupt !== undefined) {
          this.#record("interrupt_to_invalidation", at - this.#interrupt);
        }
        if (reason === "barge_in") {
          if (this.#onset !== undefined) {
            this.#record("barge_in_to_invalidation", at - this.#onset);
          }
          this.#afterBargeIn = { since: at, after: next_generation - 1 };
        }
        this.#interrupt = undefined;
        this.#onset = undefined;
        break;
      }
      case "input.speech":
        if (frame.payload.state === "ended") {
          this.#afterSpeech = { since: at, after: this.#generation };
        }
        break;
      case "output.delta":
        this.#generation = Math.max(this.#generation, frame.payload.generation);
        this.#typedText = this.#settle("typed_to_first_output", this.#typedText, frame.payload.generation, at);
        this.#afterBargeIn = this.#settle("barge_in_to_next_output", this.#afterBargeIn, frame.payload.generation, at);
        break;
      case "output.audio": {
        const g = frame.payload.generation;
        this.#generation = Math.max(this.#generation, g);
        if (frame.payload.data.length === 0) {
          break; // A chunk's empty final frame carries no sound.
        }
        this.#typedAudio = this.#settle("typed_to_first_audio", this.#typedAudio, g, at);
        this.#afterSpeech = this.#settle("speech_end_to_first_audio", this.#afterSpeech, g, at);
        this.#afterBargeIn = this.#settle("barge_in_to_next_output", this.#afterBargeIn, g, at);
        break;
      }
      default:
        break;
    }
  }

  /** Every recorded sample, in milliseconds. */
  samples(): Record<Metric, number[]> {
    return Object.fromEntries(METRICS.map((m) => [m, [...(this.#samples.get(m) ?? [])]])) as Record<Metric, number[]>;
  }

  summary(): Record<Metric, LatencySummary> {
    const out = {} as Record<Metric, LatencySummary>;
    for (const m of METRICS) {
      const v = this.#samples.get(m) ?? [];
      out[m] = { count: v.length, p50: percentile(v, 50), p95: percentile(v, 95), max: percentile(v, 100) };
    }
    return out;
  }

  #settle(metric: Metric, waiting: Waiting | undefined, generation: number, at: number): Waiting | undefined {
    if (waiting === undefined || generation <= waiting.after) {
      return waiting;
    }
    this.#record(metric, at - waiting.since);
    return undefined;
  }

  #record(metric: Metric, ms: number): void {
    this.#samples.get(metric)?.push(Math.max(0, ms));
  }
}

/**
 * Detects speech onsets in 20 ms microphone frames by level: `minFrames` frames in a row
 * above `threshold` RMS start a run, and `releaseFrames` frames below it end one. Crude, but
 * it only has to time the start of an interruption, not decide turns (the runtime does that).
 */
export class OnsetDetector {
  readonly threshold: number;
  #minFrames: number;
  #releaseFrames: number;
  #above = 0;
  #below = 0;
  #inRun = false;

  constructor(threshold = 0.02, minFrames = 2, releaseFrames = 15) {
    this.threshold = threshold;
    this.#minFrames = minFrames;
    this.#releaseFrames = releaseFrames;
  }

  /** Returns true on the frame where a new speech run starts. */
  push(frame: Float32Array): boolean {
    let sum = 0;
    for (const s of frame) {
      sum += s * s;
    }
    const loud = frame.length > 0 && Math.sqrt(sum / frame.length) >= this.threshold;
    if (loud) {
      this.#above += 1;
      this.#below = 0;
    } else {
      this.#below += 1;
      this.#above = 0;
      if (this.#below >= this.#releaseFrames) {
        this.#inRun = false;
      }
    }
    if (!this.#inRun && this.#above >= this.#minFrames) {
      this.#inRun = true;
      return true;
    }
    return false;
  }
}
