/** One attached session with a Semafore agent over WebSocket (or WebRTC, see `webrtc.ts`). */

import {
  type AudioCodec,
  type AudioOutputFormat,
  binaryKind,
  decodeOutputAudio,
  decodeWorldFrame,
  encodeAudioFrame,
  encodeImageFrame,
  Feature,
  floatToPcm16,
  IMAGE_HEADER_LEN,
  type ImageCodec,
  type OutputAudio,
  PROTOCOL_VERSION,
  ProtocolError,
  type RuntimeErrorPayload,
  type ServerFrame,
  type Welcome,
  type WorldFrame,
  type WorldOutputFormat,
} from "./protocol.ts";

/** A JSON frame from the runtime, or a decoded spoken-reply frame. */
export type Frame = ServerFrame | { type: "output.audio"; payload: OutputAudio };

export interface ConnectOptions {
  /** Features the session must have; the runtime refuses the session otherwise. */
  required?: readonly string[];
  /** Features to use when the runtime offers them. */
  optional?: readonly string[];
  /**
   * Session grant from your backend, for agents hosted on Semafore. Browsers cannot set
   * headers on a WebSocket, so it travels as the reserved `sema-grant.<grant>` subprotocol,
   * which the gateway removes before the agent sees the request.
   */
  grant?: string;
  /** Milliseconds to wait for the socket and `runtime.welcome`. Default 10 000. */
  timeoutMs?: number;
  /** WebSocket implementation; defaults to the global one (browsers, Node 22+). */
  WebSocket?: WebSocketLike;
}

/** The parts of the WebSocket constructor this client uses. */
export type WebSocketLike = new (url: string, protocols?: string | string[]) => WebSocket;

/** The runtime refused the session or reported an error. */
export class RuntimeRefused extends Error {
  override name = "RuntimeRefused";
  readonly code: string;
  readonly error: RuntimeErrorPayload;

  constructor(error: RuntimeErrorPayload) {
    super(`${error.code}: ${error.message}`);
    this.code = error.code;
    this.error = error;
  }
}

/**
 * A message channel that carries the runtime protocol: a WebSocket, or the WebRTC `control`
 * data channel. Text frames are JSON, binary frames are the protocol's binary frames.
 */
export interface Transport {
  send(data: string | Uint8Array): void;
  readonly open: boolean;
  close(code?: number): void;
  /** Set by the connection; called with each message's data. */
  onmessage: ((data: unknown) => void) | undefined;
  /** Set by the connection; called once when the channel closes or fails. */
  onclose: ((reason: string) => void) | undefined;
}

/** Adapts a WebSocket to {@link Transport}. */
export function webSocketTransport(ws: WebSocket): Transport {
  const t: Transport = {
    send: (data) => ws.send(data as string),
    get open() {
      return ws.readyState === 1;
    },
    close: (code = 1000) => ws.close(code),
    onmessage: undefined,
    onclose: undefined,
  };
  ws.onmessage = (ev: MessageEvent) => t.onmessage?.(ev.data);
  ws.onclose = (ev: CloseEvent) => t.onclose?.(ev.reason || `closed (${ev.code})`);
  ws.onerror = () => t.onclose?.("connection error");
  return t;
}

export interface AudioTrackOptions {
  sampleRate?: number;
  channels?: number;
  codec?: AudioCodec;
}

/** An open input audio track. Send `s16le` PCM (or Opus packets) in its declared format. */
export class AudioTrack {
  readonly trackId: string;
  readonly binaryId: number;
  readonly sampleRate: number;
  readonly channels: number;
  readonly codec: AudioCodec;
  #conn: AgentConnection;
  #seq = 0;
  #closed = false;

  constructor(conn: AgentConnection, trackId: string, binaryId: number, opts: Required<AudioTrackOptions>) {
    this.#conn = conn;
    this.trackId = trackId;
    this.binaryId = binaryId;
    this.sampleRate = opts.sampleRate;
    this.channels = opts.channels;
    this.codec = opts.codec;
  }

  /** Sends interleaved `s16le` PCM (20 ms per call is typical), or one Opus packet. */
  sendPcm(data: Uint8Array): void {
    if (this.#closed) {
      throw new ProtocolError(`track ${this.trackId} is closed`);
    }
    if (this.codec === "pcm_s16le" && data.length % (2 * this.channels) !== 0) {
      throw new ProtocolError("PCM must hold whole 16-bit sample frames");
    }
    this.#seq += 1;
    this.#conn._sendBinary(encodeAudioFrame(this.binaryId, this.#seq, data));
  }

  /** Sends float samples in [-1, 1] as `s16le` PCM. */
  sendFloat(samples: Float32Array): void {
    this.sendPcm(floatToPcm16(samples));
  }

  /** Closes the track; an utterance in progress is discarded. Returns the command ID. */
  close(): string {
    this.#closed = true;
    return this.#conn._command("track.close", { track_id: this.trackId });
  }
}

/** An open camera track (`video.input`). Send one encoded still per call. */
export class CameraTrack {
  readonly trackId: string;
  readonly binaryId: number;
  readonly codec: ImageCodec;
  #conn: AgentConnection;
  #seq = 0;
  #closed = false;

  constructor(conn: AgentConnection, trackId: string, binaryId: number, codec: ImageCodec) {
    this.#conn = conn;
    this.trackId = trackId;
    this.binaryId = binaryId;
    this.codec = codec;
  }

  get closed(): boolean {
    return this.#closed;
  }

  /**
   * Sends one still in the track's codec. The runtime accepts about
   * `limits.visual_samples_per_second` stills a second and drops the rest as an `overload`
   * gap, so sample at that rate. A still must fit `limits.max_image_bytes` with its header.
   */
  sendImage(image: Uint8Array, capturedAtMs = this.#conn._elapsedMs()): void {
    if (this.#closed) {
      throw new ProtocolError(`track ${this.trackId} is closed`);
    }
    const limit = this.#conn.limits["max_image_bytes"];
    if (limit !== undefined && image.length + IMAGE_HEADER_LEN > limit) {
      throw new ProtocolError(`image of ${image.length} bytes exceeds max_image_bytes ${limit}`);
    }
    this.#seq += 1;
    this.#conn._sendBinary(encodeImageFrame(this.binaryId, this.#seq, capturedAtMs, image));
  }

  /** Closes the track; the runtime forgets its stills. Returns the command ID. */
  close(): string {
    this.#closed = true;
    return this.#conn._command("track.close", { track_id: this.trackId });
  }
}

/** One attached session. Open it with {@link connectAgent}. */
export class AgentConnection implements AsyncIterable<Frame> {
  readonly welcome: Welcome;
  readonly sessionId: string;
  readonly attachmentEpoch: number;
  readonly features: readonly string[];
  readonly limits: Readonly<Record<string, number>>;
  /** Format of spoken replies when `audio.output` was negotiated. */
  readonly audioOutput: AudioOutputFormat | undefined;
  /** Highest output generation seen; {@link interrupt} targets it by default. */
  generation = 0;
  /** The world stream when `world.stream` was negotiated. */
  readonly world: WorldOutputFormat | undefined;
  /** The world episode frames must belong to; advanced by `world.status`. */
  worldEpisode = 1;
  /** The newest world frame received, whether or not {@link onWorldFrame} is set. */
  latestWorldFrame: WorldFrame | undefined;
  /**
   * Called for each world frame of the current episode. World frames never enter the frame
   * iterator: a stream at 30 fps would outrun any reader, so only the newest one matters.
   */
  onWorldFrame: ((frame: WorldFrame) => void) | undefined;
  /**
   * The highest `server_seq` received after the welcome: the cursor for `runtime.replay`
   * after a reattach.
   */
  lastServerSeq = 0;

  #transport: Transport;
  #commandWindow: string;
  #commands = 0;
  #tracks = 0;
  #trackSeq = new Map<string, number>();
  #started = Date.now();
  #queue: Frame[] = [];
  #waiters: Array<(frame: Frame | null) => void> = [];
  #closed = false;
  #closeReason: string | undefined;
  #worldActions = 0;

  /**
   * Use {@link connectAgent} or `connectAgentWebRtc`. `previous` is the earlier attachment of
   * the same session after a reattach: the runtime kept its state, so command IDs, track and
   * observation sequences, world `action_seq` and the replay cursor continue from it.
   */
  constructor(ws: Transport, welcome: Welcome, previous?: AgentConnection) {
    this.#transport = ws;
    this.welcome = welcome;
    this.sessionId = welcome.session_id;
    this.attachmentEpoch = welcome.attachment_epoch;
    this.features = welcome.payload.features ?? [];
    this.limits = welcome.payload.limits ?? {};
    this.audioOutput = welcome.payload.audio_output;
    this.world = welcome.payload.world;
    this.#commandWindow = welcome.payload.command_window.id;
    if (previous !== undefined) {
      if (previous.sessionId !== welcome.session_id) {
        throw new ProtocolError("a reattach must continue the same session");
      }
      this.#commands = previous.#commands;
      this.#tracks = previous.#tracks;
      this.#trackSeq = new Map(previous.#trackSeq);
      this.#worldActions = previous.#worldActions;
      this.generation = previous.generation;
      this.worldEpisode = previous.worldEpisode;
      this.lastServerSeq = previous.lastServerSeq;
    }
    ws.onmessage = (data) => this.#onMessage(data);
    ws.onclose = (reason) => this.#onClose(reason);
  }

  has(feature: string): boolean {
    return this.features.includes(feature);
  }

  /** Why the connection closed, once it has. */
  get closeReason(): string | undefined {
    return this.#closeReason;
  }

  // ---- sending ---------------------------------------------------------------------------

  /** Sends a user turn. */
  sendText(text: string, track = "user"): void {
    this.#observe(track, { kind: "text", text });
  }

  /** Sends a structured observation, such as a camera sample's description. */
  sendJson(value: unknown, track: string): void {
    this.#observe(track, { kind: "json", value });
  }

  /** Interrupts the current output. Returns the command ID echoed in `command.ack`. */
  interrupt(generation: number = this.generation): string {
    return this._command("interaction.interrupt", { generation });
  }

  /** Asks the runtime to cancel a task. Returns the command ID. */
  cancelTask(taskId: string): string {
    return this._command("task.cancel", { task_id: taskId });
  }

  /**
   * Asks for the reliable events after `afterServerSeq` (after a reattach). They arrive with
   * their original `server_seq`, then a `command.ack` with result `replayed`; if they are no
   * longer retained the runtime sends `runtime.error` `replay_unavailable` and a
   * `runtime.snapshot` to resume from instead.
   */
  replay(afterServerSeq: number): string {
    return this._command("runtime.replay", { after_server_seq: afterServerSeq });
  }

  /**
   * Relays a decision your backend signed for an `action.proposed` (needs `action.proposal`).
   * Returns the command ID; a refusal arrives as `runtime.error` `invalid_decision`. The
   * client cannot make or alter a decision: the token is checked against the backend's key.
   */
  decide(token: string): string {
    return this._command("action.decide", { token });
  }

  /**
   * Sends a control input to the world model (needs `world.stream`). The model samples the
   * newest one at each frame, so sending faster than its frame rate only drops older ones.
   * Returns the action's `action_seq`, which frames that reflect it carry as `actionSeq`.
   */
  worldAction(value: unknown): number {
    this.#worldActions += 1;
    this.#frame("world.action", { action_seq: this.#worldActions, value });
    return this.#worldActions;
  }

  /**
   * Starts a new world episode (when the model supports reset). Returns the command ID; the
   * new episode is announced by `world.status`, after which older frames are dropped here.
   */
  worldReset(opts: { prompt?: string; seed?: number } = {}): string {
    return this._command("world.control", { op: "reset", ...opts });
  }

  /** Pauses the world stream. Returns the command ID. */
  worldPause(): string {
    return this._command("world.control", { op: "pause" });
  }

  /** Resumes the world stream. Returns the command ID. */
  worldResume(): string {
    return this._command("world.control", { op: "resume" });
  }

  /**
   * Reports chunks `start..=end` of an output as played (needs `playback.ack`). Ranges must
   * continue the played prefix. An interrupted reply stays in the agent's history only up to
   * the last acknowledged chunk.
   */
  ackPlayed(outputId: string, generation: number, start: number, end: number): void {
    this.#frame("playback.ack", {
      output_id: outputId,
      generation,
      chunk_start_seq: start,
      chunk_end_seq: end,
    });
  }

  /** Opens an input audio track (needs `audio.input`); stream into it with `sendPcm`. */
  openAudio(trackId = "mic", opts: AudioTrackOptions = {}): AudioTrack {
    const full: Required<AudioTrackOptions> = {
      sampleRate: opts.sampleRate ?? 16_000,
      channels: opts.channels ?? 1,
      codec: opts.codec ?? "pcm_s16le",
    };
    if (!this.has(Feature.audioInput)) {
      throw new ProtocolError("the session did not negotiate audio.input");
    }
    if (full.codec === "opus" && !this.has(Feature.audioOpus)) {
      throw new ProtocolError("the session did not negotiate audio.opus");
    }
    this.#tracks += 1;
    this._command("track.open", {
      track_id: trackId,
      binary_id: this.#tracks,
      codec: full.codec,
      sample_rate: full.sampleRate,
      channels: full.channels,
    });
    return new AudioTrack(this, trackId, this.#tracks, full);
  }

  /** Opens a camera track (needs `video.input`); send stills into it with `sendImage`. */
  openCamera(trackId = "camera", codec: ImageCodec = "jpeg"): CameraTrack {
    if (!this.has(Feature.videoInput)) {
      throw new ProtocolError("the session did not negotiate video.input");
    }
    this.#tracks += 1;
    this._command("track.open", { track_id: trackId, binary_id: this.#tracks, codec });
    return new CameraTrack(this, trackId, this.#tracks, codec);
  }

  /** @internal Milliseconds since the session attached, the default capture clock. */
  _elapsedMs(): number {
    return Date.now() - this.#started;
  }

  close(): void {
    this.#transport.close(1000);
  }

  // ---- receiving -------------------------------------------------------------------------

  /** The next frame, or `null` once the connection has closed. */
  recv(): Promise<Frame | null> {
    const next = this.#queue.shift();
    if (next !== undefined) {
      return Promise.resolve(next);
    }
    if (this.#closed) {
      return Promise.resolve(null);
    }
    return new Promise((resolve) => this.#waiters.push(resolve));
  }

  async *[Symbol.asyncIterator](): AsyncIterator<Frame> {
    for (let f = await this.recv(); f !== null; f = await this.recv()) {
      yield f;
    }
  }

  /** Collects `output.delta` text until the output completes or is invalidated. */
  async reply(): Promise<string> {
    let text = "";
    for await (const f of this) {
      if (f.type === "output.delta") {
        text += f.payload.text;
      } else if (f.type === "output.completed" || f.type === "output.invalidated") {
        break;
      } else if (f.type === "runtime.error") {
        throw new RuntimeRefused(f.payload);
      }
    }
    return text;
  }

  // ---- internals -------------------------------------------------------------------------

  /** @internal */
  _command(type: string, payload: Record<string, unknown>): string {
    this.#commands += 1;
    const id = `cmd_${this.#commands}`;
    this.#frame(type, payload, id);
    return id;
  }

  /** @internal */
  _sendBinary(bytes: Uint8Array): void {
    this.#send(bytes);
  }

  #observe(track: string, data: Record<string, unknown>): void {
    const seq = (this.#trackSeq.get(track) ?? 0) + 1;
    this.#trackSeq.set(track, seq);
    this.#frame("observation.submit", {
      track_id: track,
      track_seq: seq,
      captured_at: Date.now() - this.#started,
      data,
    });
  }

  #frame(type: string, payload: Record<string, unknown>, commandId?: string): void {
    const frame: Record<string, unknown> = {
      v: PROTOCOL_VERSION,
      type,
      session_id: this.sessionId,
      attachment_epoch: this.attachmentEpoch,
      payload,
    };
    if (commandId !== undefined) {
      frame["command_window"] = this.#commandWindow;
      frame["command_id"] = commandId;
    }
    this.#send(JSON.stringify(frame));
  }

  #send(data: string | Uint8Array): void {
    if (this.#closed || !this.#transport.open) {
      throw new ProtocolError(`connection is closed${this.#closeReason ? `: ${this.#closeReason}` : ""}`);
    }
    this.#transport.send(data);
  }

  #onMessage(data: unknown): void {
    if (this.world !== undefined && typeof data !== "string") {
      const bytes = asBytes(data);
      if (bytes !== undefined && binaryKind(bytes) === 4) {
        this.#onWorldFrame(bytes);
        return;
      }
    }
    let frame: Frame;
    try {
      frame = parseFrame(data, this.audioOutput?.binary_id);
    } catch (e) {
      this.#onClose(`invalid frame from the runtime: ${(e as Error).message}`);
      this.#transport.close(1002);
      return;
    }
    const seq = (frame as { server_seq?: unknown }).server_seq;
    if (typeof seq === "number" && seq > this.lastServerSeq) {
      this.lastServerSeq = seq;
    }
    if (frame.type === "output.delta") {
      this.generation = Math.max(this.generation, frame.payload.generation);
    } else if (frame.type === "output.invalidated") {
      this.generation = Math.max(this.generation, frame.payload.next_generation);
    } else if (frame.type === "world.status") {
      this.worldEpisode = Math.max(this.worldEpisode, frame.payload.episode);
    }
    const waiter = this.#waiters.shift();
    if (waiter) {
      waiter(frame);
    } else {
      this.#queue.push(frame);
    }
  }

  #onWorldFrame(bytes: Uint8Array): void {
    let frame: WorldFrame;
    try {
      frame = decodeWorldFrame(bytes);
    } catch (e) {
      this.#onClose(`invalid world frame from the runtime: ${(e as Error).message}`);
      this.#transport.close(1002);
      return;
    }
    // Frames in flight when a reset was accepted belong to the older episode.
    if (frame.binaryId !== this.world?.binary_id || frame.episode < this.worldEpisode) {
      return;
    }
    this.worldEpisode = frame.episode;
    this.latestWorldFrame = frame;
    this.onWorldFrame?.(frame);
  }

  #onClose(reason: string): void {
    if (this.#closed) {
      return;
    }
    this.#closed = true;
    this.#closeReason = reason;
    for (const w of this.#waiters.splice(0)) {
      w(null);
    }
  }
}

function parseFrame(data: unknown, outputBinaryId: number | undefined): Frame {
  if (typeof data === "string") {
    const value: unknown = JSON.parse(data);
    if (typeof value !== "object" || value === null || typeof (value as { type?: unknown }).type !== "string") {
      throw new ProtocolError("not a frame");
    }
    return value as Frame;
  }
  const bytes = asBytes(data);
  if (bytes === undefined) {
    throw new ProtocolError("unsupported message data");
  }
  const audio = decodeOutputAudio(bytes);
  if (outputBinaryId !== undefined && audio.binaryId !== outputBinaryId) {
    throw new ProtocolError(`audio for unknown binary_id ${audio.binaryId}`);
  }
  return { type: "output.audio", payload: audio };
}

function asBytes(data: unknown): Uint8Array | undefined {
  if (data instanceof ArrayBuffer) {
    return new Uint8Array(data);
  }
  return ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : undefined;
}

/**
 * Connects, negotiates with `runtime.hello` and returns the attached session.
 *
 * ```ts
 * const conn = await connectAgent("wss://my-agent.example/", {
 *   optional: ["audio.input", "audio.output", "playback.ack"],
 * });
 * conn.sendText("hello");
 * console.log(await conn.reply());
 * ```
 */
export async function connectAgent(url: string, opts: ConnectOptions = {}): Promise<AgentConnection> {
  if (!/^wss?:\/\//.test(url)) {
    throw new ProtocolError("url must start with ws:// or wss://");
  }
  const Ctor = opts.WebSocket ?? (globalThis as { WebSocket?: WebSocketLike }).WebSocket;
  if (Ctor === undefined) {
    throw new ProtocolError("no WebSocket implementation is available");
  }
  const protocols = opts.grant ? [`sema-grant.${opts.grant}`] : [];
  const ws = new Ctor(url, protocols);
  ws.binaryType = "arraybuffer";
  const timeoutMs = opts.timeoutMs ?? 10_000;
  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => {
      ws.onopen = ws.onerror = ws.onclose = null;
      ws.close();
      reject(new Error("timed out connecting to the agent"));
    }, timeoutMs);
    ws.onopen = () => {
      clearTimeout(timer);
      resolve();
    };
    ws.onerror = () => {
      clearTimeout(timer);
      reject(new Error("could not connect to the agent"));
    };
    ws.onclose = (ev: CloseEvent) => {
      clearTimeout(timer);
      reject(new Error(`the agent closed the connection (${ev.code})`));
    };
  });
  ws.onopen = null;
  const transport = webSocketTransport(ws);
  const welcome = await negotiate(transport, opts, timeoutMs);
  return new AgentConnection(transport, welcome);
}

/**
 * Sends `runtime.hello` on an open transport and waits for `runtime.welcome`. Closes the
 * transport and rejects on a refusal, a wrong first frame, a close or the timeout.
 */
export async function negotiate(
  transport: Transport,
  opts: Pick<ConnectOptions, "required" | "optional">,
  timeoutMs: number,
): Promise<Welcome> {
  return await new Promise<Welcome>((resolve, reject) => {
    const settle = (): void => {
      clearTimeout(timer);
      transport.onmessage = transport.onclose = undefined;
    };
    const fail = (err: Error): void => {
      settle();
      try {
        transport.close();
      } catch {
        // Already closed.
      }
      reject(err);
    };
    const timer = setTimeout(() => fail(new Error("timed out waiting for runtime.welcome")), timeoutMs);
    transport.onclose = (reason) => fail(new Error(`the agent closed the connection during negotiation (${reason})`));
    transport.onmessage = (data) => {
      let frame: { type?: string; payload?: unknown };
      try {
        frame = JSON.parse(typeof data === "string" ? data : "") as { type?: string; payload?: unknown };
      } catch {
        fail(new ProtocolError("expected runtime.welcome, got a non-JSON frame"));
        return;
      }
      if (frame.type === "runtime.error") {
        fail(new RuntimeRefused(frame.payload as RuntimeErrorPayload));
      } else if (frame.type !== "runtime.welcome") {
        fail(new ProtocolError(`expected runtime.welcome, got ${frame.type}`));
      } else {
        settle();
        resolve(frame as Welcome);
      }
    };
    transport.send(
      JSON.stringify({
        v: PROTOCOL_VERSION,
        type: "runtime.hello",
        payload: {
          versions: [PROTOCOL_VERSION],
          required: [...(opts.required ?? [Feature.textControl])],
          optional: [...(opts.optional ?? [Feature.taskStatus])],
        },
      }),
    );
  });
}
