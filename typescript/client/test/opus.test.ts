import assert from "node:assert/strict";
import { test } from "node:test";
import {
  type AgentConnection,
  type AudioSink,
  type DecodedAudio,
  opusSupported,
  type PacketDecoder,
  ProtocolError,
  ReplyPlayer,
  type WebCodecs,
  WebCodecsOpusDecoder,
  WebCodecsOpusEncoder,
} from "../src/index.ts";
import type { Frame, OutputAudio } from "../src/index.ts";

// ---- fake WebCodecs ---------------------------------------------------------------------

/** Planar float audio standing in for `AudioData`. */
class FakeAudioData {
  static made: FakeAudioData[] = [];
  readonly numberOfFrames: number;
  readonly numberOfChannels: number;
  readonly sampleRate: number;
  readonly timestamp: number;
  readonly planes: Float32Array[];
  closed = false;

  constructor(init: { sampleRate: number; numberOfFrames: number; numberOfChannels: number; timestamp: number; data?: Float32Array; planes?: Float32Array[] }) {
    this.sampleRate = init.sampleRate;
    this.numberOfFrames = init.numberOfFrames;
    this.numberOfChannels = init.numberOfChannels;
    this.timestamp = init.timestamp;
    this.planes = init.planes ?? [init.data!.slice()];
    FakeAudioData.made.push(this);
  }

  copyTo(dest: Float32Array, opts: { planeIndex: number }): void {
    dest.set(this.planes[opts.planeIndex]!);
  }

  close(): void {
    this.closed = true;
  }
}

class FakeChunk {
  readonly data: Uint8Array;
  readonly timestamp: number;
  readonly byteLength: number;
  constructor(init: { type: string; timestamp: number; data: Uint8Array }) {
    this.data = init.data;
    this.timestamp = init.timestamp;
    this.byteLength = init.data.length;
  }
  copyTo(dest: Uint8Array): void {
    dest.set(this.data);
  }
}

/**
 * "Decodes" a packet to `packet[0]` × 10 ms of stereo audio after a short delay, in order; a
 * packet starting with 0xff is a codec error.
 */
class FakeDecoder {
  static instances: FakeDecoder[] = [];
  static supported = true;
  state = "unconfigured";
  config: { sampleRate: number; numberOfChannels: number } | undefined;
  #init: { output(d: unknown): void; error(e: DOMException): void };
  #queue = Promise.resolve();

  constructor(init: { output(d: unknown): void; error(e: DOMException): void }) {
    this.#init = init;
    FakeDecoder.instances.push(this);
  }
  static async isConfigSupported() {
    return { supported: FakeDecoder.supported };
  }
  configure(config: { sampleRate: number; numberOfChannels: number }): void {
    this.config = config;
    this.state = "configured";
  }
  decode(chunk: FakeChunk): void {
    const [first = 0] = chunk.data;
    this.#queue = this.#queue.then(async () => {
      await new Promise((r) => setTimeout(r, 1));
      if (this.state !== "configured") return;
      if (first === 0xff) {
        this.state = "closed";
        this.#init.error(new DOMException("bad packet", "EncodingError"));
        return;
      }
      const rate = this.config!.sampleRate;
      const n = (first * rate) / 100;
      this.#init.output(
        new FakeAudioData({
          sampleRate: rate,
          numberOfFrames: n,
          numberOfChannels: 2,
          timestamp: chunk.timestamp,
          planes: [new Float32Array(n).fill(0.2), new Float32Array(n).fill(0.6)],
        }),
      );
    });
  }
  close(): void {
    this.state = "closed";
  }
}

/** Emits one 3-byte packet per 960 samples given (20 ms at 48 kHz). */
class FakeEncoder {
  static last: FakeEncoder | undefined;
  config: Record<string, unknown> | undefined;
  state = "unconfigured";
  seen: FakeAudioData[] = [];
  #init: { output(c: FakeChunk): void; error(e: DOMException): void };
  #buffered = 0;
  #packets = 0;

  constructor(init: { output(c: FakeChunk): void; error(e: DOMException): void }) {
    this.#init = init;
    FakeEncoder.last = this;
  }
  static async isConfigSupported() {
    return { supported: true };
  }
  configure(config: Record<string, unknown>): void {
    this.config = config;
    this.state = "configured";
  }
  encode(data: FakeAudioData): void {
    this.seen.push(data);
    this.#buffered += data.numberOfFrames;
    while (this.#buffered >= 960) {
      this.#buffered -= 960;
      this.#packets += 1;
      this.#init.output(new FakeChunk({ type: "key", timestamp: 0, data: new Uint8Array([this.#packets, 0, 0]) }));
    }
  }
  fail(): void {
    this.#init.error(new DOMException("boom", "EncodingError"));
  }
  async flush(): Promise<void> {}
  close(): void {
    this.state = "closed";
  }
}

const CODECS = {
  AudioDecoder: FakeDecoder,
  AudioEncoder: FakeEncoder,
  AudioData: FakeAudioData,
  EncodedAudioChunk: FakeChunk,
} as unknown as WebCodecs;

// ---- helpers ----------------------------------------------------------------------------

class ManualSink implements AudioSink {
  currentTime = 0;
  played: Array<{ seconds: number; rate: number; at: number }> = [];
  stopped = 0;
  play(samples: Float32Array, rate: number, at: number) {
    this.played.push({ seconds: samples.length / rate, rate, at });
    return { stop: () => void (this.stopped += 1) };
  }
}

function audio(generation: number, chunkSeq: number, seq: number, last: boolean, data: number[]): Frame {
  const payload: OutputAudio = { binaryId: 1, seq, generation, chunkSeq, last, data: new Uint8Array(data) };
  return { type: "output.audio", payload };
}

function delta(generation: number, chunk: number): Frame {
  return {
    type: "output.delta",
    payload: { output_id: `out_${generation}`, generation, context_version: 1, chunk_seq: chunk, text: "x" },
  } as Frame;
}

/** Decodes each packet to `packet[0]` × 10 ms at 1 kHz, resolving later packets first. */
function reversedDecoder(): PacketDecoder & { pending: Array<() => void>; release(): void } {
  const pending: Array<() => void> = [];
  return {
    pending,
    decode(packet: Uint8Array) {
      const n = (packet[0] ?? 0) * 10;
      return new Promise<DecodedAudio>((resolve, reject) => {
        pending.push(() => (packet[0] === 0xff ? reject(new Error("bad")) : resolve({ samples: new Float32Array(n), sampleRate: 1000 })));
      });
    },
    release() {
      for (const p of pending.splice(0).reverse()) p();
    },
    close() {},
  };
}

// ---- tests ------------------------------------------------------------------------------

test("opus support is reported only when WebCodecs can decode (and encode when asked)", async () => {
  assert.equal(await opusSupported({}, {}), false);
  assert.equal(await opusSupported({}, CODECS), true);
  assert.equal(await opusSupported({ encode: true }, { ...CODECS, AudioEncoder: undefined } as unknown as Partial<WebCodecs>), false);
  assert.equal(await opusSupported({ encode: true }, CODECS), true);
  FakeDecoder.supported = false;
  try {
    assert.equal(await opusSupported({}, CODECS), false);
  } finally {
    FakeDecoder.supported = true;
  }
});

test("the WebCodecs decoder matches outputs to packets in order, downmixes, and recovers after an error", async () => {
  assert.throws(() => new WebCodecsOpusDecoder(44_100, 1, CODECS), ProtocolError);
  assert.throws(() => new WebCodecsOpusDecoder(48_000, 1, {}), /no WebCodecs AudioDecoder/);
  FakeDecoder.instances = [];
  const dec = new WebCodecsOpusDecoder(24_000, 2, CODECS);
  const [a, b] = await Promise.all([dec.decode(new Uint8Array([2])), dec.decode(new Uint8Array([4]))]);
  assert.equal(a.samples.length, 480); // 20 ms at 24 kHz
  assert.equal(b.samples.length, 960);
  assert.equal(a.sampleRate, 24_000);
  assert.ok(Math.abs((a.samples[0] ?? 0) - 0.4) < 1e-6, "stereo is averaged to mono");
  assert.deepEqual(FakeDecoder.instances[0]?.config, { codec: "opus", sampleRate: 24_000, numberOfChannels: 2 });
  assert.ok(FakeAudioData.made.slice(-2).every((d) => d.closed), "outputs are closed after copying");

  const bad = dec.decode(new Uint8Array([0xff]));
  const queued = dec.decode(new Uint8Array([1]));
  await assert.rejects(bad, /Opus decode failed: bad packet/);
  await assert.rejects(queued, /Opus decode failed/);
  const again = await dec.decode(new Uint8Array([1]));
  assert.equal(again.samples.length, 240, "a fresh decoder takes the next packet");
  assert.equal(FakeDecoder.instances.length, 2);
  dec.close();
  assert.equal(FakeDecoder.instances[1]?.state, "closed");
});

test("decoded reply audio is scheduled in arrival order, even when decodes finish out of order", async () => {
  const sink = new ManualSink();
  const acks: string[] = [];
  const decoder = reversedDecoder();
  const p = new ReplyPlayer(sink, 1000, (id, g, s, e) => acks.push(`${id}/${g}:${s}-${e}`), { leadSeconds: 0, decoder });
  p.handle(delta(1, 1));
  p.handle(audio(1, 1, 1, false, [10])); // 100 ms
  p.handle(audio(1, 1, 2, true, [20])); // 200 ms, ends chunk 1
  p.handle(audio(1, 2, 3, true, [])); // a silent transcript chunk: no decode
  assert.equal(sink.played.length, 0, "nothing plays before it is decoded");
  decoder.release();
  await p.settled();
  assert.deepEqual(
    sink.played.map((x) => [x.seconds, x.at]),
    [
      [0.1, 0],
      [0.2, 0.1],
    ],
  );
  sink.currentTime = 0.31;
  p.tick();
  assert.deepEqual(acks, ["out_1/1:1-2"], "both chunks heard once the decoded audio has played");
});

test("a packet that fails to decode is reported and its chunk still completes", async () => {
  const sink = new ManualSink();
  const acks: string[] = [];
  const errors: string[] = [];
  const decoder = reversedDecoder();
  const p = new ReplyPlayer(sink, 1000, (id, g, s, e) => acks.push(`${id}/${g}:${s}-${e}`), {
    leadSeconds: 0,
    decoder,
    onError: (e) => errors.push(e.message),
  });
  p.handle(delta(1, 1));
  p.handle(audio(1, 1, 1, false, [10]));
  p.handle(audio(1, 1, 2, true, [0xff]));
  decoder.release();
  await p.settled();
  assert.deepEqual(errors, ["bad"]);
  assert.equal(sink.played.length, 1);
  sink.currentTime = 1;
  p.tick();
  assert.deepEqual(acks, ["out_1/1:1-1"]);
});

test("audio of an invalidated generation is dropped even if it was still decoding", async () => {
  const sink = new ManualSink();
  const acks: string[] = [];
  const decoder = reversedDecoder();
  const p = new ReplyPlayer(sink, 1000, (id, g, s, e) => acks.push(`${id}/${g}:${s}-${e}`), { leadSeconds: 0, decoder });
  p.handle(delta(1, 1));
  p.handle(audio(1, 1, 1, true, [10]));
  p.handle({ type: "output.invalidated", payload: { output_id: "out_1", generation: 1, next_generation: 2, reason: "user_interrupt" } } as unknown as Frame);
  p.handle(audio(1, 2, 2, true, [10])); // late frame of the old generation: never decoded
  p.handle(delta(2, 1));
  p.handle(audio(2, 1, 3, true, [30]));
  assert.equal(decoder.pending.length, 2, "only frames of live generations are decoded");
  decoder.release();
  await p.settled();
  assert.deepEqual(sink.played.map((x) => x.seconds), [0.3]);
  sink.currentTime = 1;
  p.tick();
  assert.deepEqual(acks, ["out_2/2:1-1"]);
});

test("ReplyPlayer.for decodes Opus replies with WebCodecs and refuses without it", async () => {
  const conn = (format: object, features: string[] = ["playback.ack"]) =>
    ({ audioOutput: format, has: (f: string) => features.includes(f), ackPlayed() {} }) as unknown as AgentConnection;
  const opus = { binary_id: 1, codec: "opus", sample_rate: 48_000, channels: 1 };
  assert.throws(() => ReplyPlayer.for(conn(opus), new ManualSink(), { codecs: {} }), /no WebCodecs/);
  assert.throws(() => ReplyPlayer.for(conn({ ...opus, codec: "pcm_s16le", channels: 2 }), new ManualSink()), /unsupported reply audio/);
  const sink = new ManualSink();
  const p = ReplyPlayer.for(conn(opus), sink, { codecs: CODECS, leadSeconds: 0 });
  p.handle(audio(1, 1, 1, true, [4]));
  await p.settled();
  assert.deepEqual(sink.played, [{ seconds: 0.04, rate: 48_000, at: 0 }]);
  p.close();
});

test("the WebCodecs encoder sends speech-tuned Opus packets with running timestamps", () => {
  assert.throws(() => new WebCodecsOpusEncoder(() => {}, { sampleRate: 44_100 }, CODECS), /cannot run at 44100/);
  const packets: number[] = [];
  const errors: string[] = [];
  const enc = new WebCodecsOpusEncoder((p) => packets.push(p[0] ?? 0), { onError: (e) => errors.push(e.message) }, CODECS);
  const fake = FakeEncoder.last!;
  assert.deepEqual(fake.config, {
    codec: "opus",
    sampleRate: 48_000,
    numberOfChannels: 1,
    bitrate: 32_000,
    opus: { frameDuration: 20_000, useinbandfec: true },
  });
  enc.encode(new Float32Array(480));
  enc.encode(new Float32Array(0)); // ignored
  enc.encode(new Float32Array(960));
  enc.encode(new Float32Array(480));
  assert.deepEqual(packets, [1, 2]);
  assert.deepEqual(fake.seen.map((d) => d.timestamp), [0, 10_000, 30_000]);
  assert.ok(fake.seen.every((d) => d.closed), "input audio is released after encoding");
  fake.fail();
  enc.encode(new Float32Array(960));
  assert.deepEqual(packets, [1, 2], "nothing is sent after an encoder error");
  assert.deepEqual(errors, ["Opus encode failed: boom"]);
  enc.close();
  assert.equal(fake.state, "closed");
});
