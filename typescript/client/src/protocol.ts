/**
 * Semafore runtime protocol v1 (WebSocket profile): frame types and binary media framing.
 * Mirrors `sdk/crates/semafore-protocol`; the JSON Schemas are in `sdk/protocol/v1`.
 */

export const PROTOCOL_VERSION = "1.0";

/** Optional features a client may negotiate in `runtime.hello`. */
export const Feature = {
  textControl: "text.control",
  taskStatus: "task.status",
  playbackAck: "playback.ack",
  audioInput: "audio.input",
  audioOutput: "audio.output",
  audioOpus: "audio.opus",
  videoInput: "video.input",
  actionProposal: "action.proposal",
  residentReattach: "resident.reattach",
  worldStream: "world.stream",
  appEvents: "app.events",
} as const;

export type AudioCodec = "pcm_s16le" | "opus";

/** Still formats a camera track (`video.input`) carries, one whole image per frame. */
export type ImageCodec = "jpeg" | "png" | "webp";

export interface AudioOutputFormat {
  binary_id: number;
  codec: AudioCodec;
  sample_rate: number;
  channels: number;
}

/** How world frames are encoded (`world.stream`). `rgb24` is raw 8-bit RGB, row-major. */
export type WorldCodec = "jpeg" | "png" | "webp" | "rgb24";

/** The session's world stream, announced as `world` in `runtime.welcome`. */
export interface WorldOutputFormat {
  binary_id: number;
  model: string;
  codec: WorldCodec;
  width: number;
  height: number;
  fps: number;
  capabilities: {
    reset: boolean;
    pause: boolean;
    text_prompt: boolean;
    /** JSON Schema of an action's `value`, as the model documents it. */
    action_schema: unknown;
  };
}

export type WorldState = "running" | "paused" | "failed" | "closed";

export interface WorldStatus {
  episode: number;
  state: WorldState;
  reason?: string;
}

export interface AppEvent {
  topic: string;
  data: unknown;
  context_version: number;
  generation?: number;
}

export interface Welcome {
  v: string;
  type: "runtime.welcome";
  session_id: string;
  attachment_epoch: number;
  server_seq: number;
  payload: {
    version: string;
    features: string[];
    limits: Record<string, number>;
    command_window: { id: string };
    audio_output?: AudioOutputFormat;
    world?: WorldOutputFormat;
    [key: string]: unknown;
  };
}

export interface OutputDelta {
  output_id: string;
  generation: number;
  context_version: number;
  chunk_seq: number;
  text: string;
}

export interface OutputCompleted {
  output_id: string;
  generation: number;
  context_version: number;
  last_chunk_seq: number;
}

export interface OutputInvalidated {
  generation: number;
  next_generation: number;
  reason: string;
  last_sent_chunk_seq?: number;
  last_played_chunk_seq?: number;
}

export interface RuntimeErrorPayload {
  code: string;
  message: string;
  [key: string]: unknown;
}

export interface InputSpeech {
  track_id: string;
  state: "started" | "ended";
  start_us: number;
  end_us?: number;
}

/**
 * A durable action the agent proposed (`action.proposal`). Nothing has run: show it to the
 * user, have your backend sign a decision bound to `proposal_id` and `argument_digest`, and
 * relay the token with `AgentConnection.decide`.
 */
export interface ActionProposed {
  proposal_id: string;
  action_id: string;
  name: string;
  schema_version: number;
  arguments: unknown;
  argument_digest: string;
  policy: string;
  generation: number;
  expires_at_ms: number;
}

/** Where an action stands; `unknown` means the outcome is being reconciled, not failed. */
export type ActionState =
  | "proposed"
  | "awaiting_confirmation"
  | "authorized"
  | "executing"
  | "succeeded"
  | "failed"
  | "unknown"
  | "cancelled";

export interface ActionStatus {
  action_id: string;
  proposal_id: string;
  state: ActionState;
  reason?: string;
  result?: unknown;
  revoke_requested?: boolean;
}

/** A JSON frame from the runtime. Unknown types pass through untyped. */
export type ServerFrame =
  | Envelope<"app.event", AppEvent>
  | Envelope<"output.delta", OutputDelta>
  | Envelope<"output.completed", OutputCompleted>
  | Envelope<"output.invalidated", OutputInvalidated>
  | Envelope<"runtime.error", RuntimeErrorPayload>
  | Envelope<"input.speech", InputSpeech>
  | Envelope<"command.ack", Record<string, unknown>>
  | Envelope<"task.status", Record<string, unknown>>
  | Envelope<"action.proposed", ActionProposed>
  | Envelope<"action.status", ActionStatus>
  | Envelope<"observation.gap", Record<string, unknown>>
  | Envelope<"runtime.snapshot", Record<string, unknown>>
  | Envelope<"world.status", WorldStatus>;

export interface Envelope<T extends string, P> {
  v: string;
  type: T;
  session_id: string;
  attachment_epoch: number;
  server_seq: number;
  reply_to?: string;
  payload: P;
}

/** One frame of a spoken reply (binary kind 2). */
export interface OutputAudio {
  binaryId: number;
  seq: number;
  generation: number;
  /** The `output.delta` chunk whose text this audio speaks. */
  chunkSeq: number;
  /** Last frame of its chunk: the chunk's audio is complete. */
  last: boolean;
  /** Codec data: `s16le` PCM, or one Opus packet. */
  data: Uint8Array;
}

/** One frame of the world stream (binary kind 4). */
export interface WorldFrame {
  binaryId: number;
  episode: number;
  /** Counts from 1 within the episode, including frames that were dropped. */
  seq: number;
  /** The newest `world.action` this frame reflects, if any. */
  actionSeq: number | undefined;
  /** Model time since the episode began. */
  ptsMs: number;
  /** One frame in the announced codec. */
  data: Uint8Array;
}

export class ProtocolError extends Error {
  override name = "ProtocolError";
}

const KIND_AUDIO = 1;
const KIND_OUTPUT_AUDIO = 2;
const HEADER_LEN = 8;
const OUTPUT_HEADER_LEN = 24;
const KIND_IMAGE = 3;
/** Header length of a camera still frame. */
export const IMAGE_HEADER_LEN = 16;
const FLAG_LAST_IN_CHUNK = 1;
const KIND_WORLD = 4;
/** Header length of a world frame. */
export const WORLD_HEADER_LEN = 36;

/** The kind byte of a binary frame. */
export function binaryKind(bytes: Uint8Array): number | undefined {
  return bytes[0];
}

/** Parses a world frame (kind 4, 36-byte big-endian header). */
export function decodeWorldFrame(bytes: Uint8Array): WorldFrame {
  if (bytes.length < WORLD_HEADER_LEN) {
    throw new ProtocolError("world frame shorter than its header");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (view.getUint8(0) !== KIND_WORLD) {
    throw new ProtocolError(`unknown binary frame kind ${view.getUint8(0)}`);
  }
  if (view.getUint8(1) !== 0) {
    throw new ProtocolError("reserved byte must be 0");
  }
  const seq = safeNumber(view.getBigUint64(12));
  if (seq === 0) {
    throw new ProtocolError("sequence numbers start at 1");
  }
  const actionSeq = safeNumber(view.getBigUint64(20));
  return {
    binaryId: view.getUint16(2),
    episode: safeNumber(view.getBigUint64(4)),
    seq,
    actionSeq: actionSeq === 0 ? undefined : actionSeq,
    ptsMs: safeNumber(view.getBigUint64(28)),
    data: bytes.subarray(WORLD_HEADER_LEN),
  };
}

/** Builds a world frame (for tests and simulators). */
export function encodeWorldFrame(frame: Omit<WorldFrame, "data"> & { data: Uint8Array }): Uint8Array {
  const out = new Uint8Array(WORLD_HEADER_LEN + frame.data.length);
  const view = new DataView(out.buffer);
  view.setUint8(0, KIND_WORLD);
  view.setUint16(2, frame.binaryId);
  view.setBigUint64(4, BigInt(frame.episode));
  view.setBigUint64(12, BigInt(frame.seq));
  view.setBigUint64(20, BigInt(frame.actionSeq ?? 0));
  view.setBigUint64(28, BigInt(frame.ptsMs));
  out.set(frame.data, WORLD_HEADER_LEN);
  return out;
}

/** Builds an input audio frame: kind 1, reserved 0, `binary_id`, track sequence (from 1). */
export function encodeAudioFrame(binaryId: number, seq: number, payload: Uint8Array): Uint8Array {
  if (!Number.isInteger(binaryId) || binaryId < 1 || binaryId > 0xffff) {
    throw new ProtocolError("binary_id must be 1..65535");
  }
  if (!Number.isInteger(seq) || seq < 1 || seq > 0xffffffff) {
    throw new ProtocolError("sequence numbers start at 1 and fit 32 bits");
  }
  const out = new Uint8Array(HEADER_LEN + payload.length);
  const view = new DataView(out.buffer);
  view.setUint8(0, KIND_AUDIO);
  view.setUint16(2, binaryId);
  view.setUint32(4, seq);
  out.set(payload, HEADER_LEN);
  return out;
}

/**
 * Builds a camera still frame (kind 3): a 16-byte big-endian header (kind, reserved,
 * `binary_id`, seq from 1, capture time in milliseconds as u64) and one encoded image.
 */
export function encodeImageFrame(
  binaryId: number,
  seq: number,
  capturedAtMs: number,
  payload: Uint8Array,
): Uint8Array {
  if (!Number.isInteger(binaryId) || binaryId < 1 || binaryId > 0xffff) {
    throw new ProtocolError("binary_id must be 1..65535");
  }
  if (!Number.isInteger(seq) || seq < 1 || seq > 0xffffffff) {
    throw new ProtocolError("sequence numbers start at 1 and fit 32 bits");
  }
  if (!Number.isSafeInteger(capturedAtMs) || capturedAtMs < 0) {
    throw new ProtocolError("capture time must be a non-negative integer of milliseconds");
  }
  const out = new Uint8Array(IMAGE_HEADER_LEN + payload.length);
  const view = new DataView(out.buffer);
  view.setUint8(0, KIND_IMAGE);
  view.setUint16(2, binaryId);
  view.setUint32(4, seq);
  view.setBigUint64(8, BigInt(capturedAtMs));
  out.set(payload, IMAGE_HEADER_LEN);
  return out;
}

/** Parses an output audio frame (kind 2, 24-byte big-endian header). */
export function decodeOutputAudio(bytes: Uint8Array): OutputAudio {
  if (bytes.length < OUTPUT_HEADER_LEN) {
    throw new ProtocolError("output audio frame shorter than its header");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (view.getUint8(0) !== KIND_OUTPUT_AUDIO) {
    throw new ProtocolError(`unknown binary frame kind ${view.getUint8(0)}`);
  }
  const flags = view.getUint8(1);
  if ((flags & ~FLAG_LAST_IN_CHUNK) !== 0) {
    throw new ProtocolError("reserved flag bits must be 0");
  }
  const seq = view.getUint32(4);
  if (seq === 0) {
    throw new ProtocolError("sequence numbers start at 1");
  }
  return {
    binaryId: view.getUint16(2),
    seq,
    generation: safeNumber(view.getBigUint64(8)),
    chunkSeq: safeNumber(view.getBigUint64(16)),
    last: (flags & FLAG_LAST_IN_CHUNK) !== 0,
    data: bytes.subarray(OUTPUT_HEADER_LEN),
  };
}

function safeNumber(v: bigint): number {
  if (v > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new ProtocolError("counter exceeds the safe integer range");
  }
  return Number(v);
}

/** Converts float samples in [-1, 1] to `s16le` bytes. */
export function floatToPcm16(samples: Float32Array): Uint8Array {
  const out = new Uint8Array(samples.length * 2);
  const view = new DataView(out.buffer);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i] ?? 0));
    view.setInt16(i * 2, s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff), true);
  }
  return out;
}

/** Converts `s16le` bytes to float samples in [-1, 1). */
export function pcm16ToFloat(bytes: Uint8Array): Float32Array {
  if (bytes.length % 2 !== 0) {
    throw new ProtocolError("PCM must hold whole 16-bit samples");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = new Float32Array(bytes.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = view.getInt16(i * 2, true) / 0x8000;
  }
  return out;
}

/**
 * Streaming linear resampler for mono audio. Keeps its phase across calls, so a microphone
 * at 48 kHz can be fed in render-quantum pieces and come out at 16 kHz without seams.
 */
export class Resampler {
  readonly from: number;
  readonly to: number;
  /** Next output position, as an index into [previous last sample, ...input]. */
  #pos = 1;
  #prev = 0;

  constructor(from: number, to: number) {
    if (!(from > 0 && to > 0)) {
      throw new ProtocolError("sample rates must be positive");
    }
    this.from = from;
    this.to = to;
  }

  process(input: Float32Array): Float32Array {
    if (this.from === this.to) {
      return input.slice();
    }
    const step = this.from / this.to;
    const at = (i: number): number => (i === 0 ? this.#prev : (input[i - 1] ?? 0));
    const out: number[] = [];
    while (this.#pos < input.length) {
      const i = Math.floor(this.#pos);
      const frac = this.#pos - i;
      out.push(at(i) + (at(i + 1) - at(i)) * frac);
      this.#pos += step;
    }
    if (input.length > 0) {
      this.#prev = input[input.length - 1] ?? 0;
      this.#pos -= input.length;
    }
    return Float32Array.from(out);
  }
}
