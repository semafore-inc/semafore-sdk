import assert from "node:assert/strict";
import { test } from "node:test";
import {
  Camera,
  CameraTrack,
  decodeOutputAudio,
  decodeWorldFrame,
  encodeAudioFrame,
  encodeWorldFrame,
  encodeImageFrame,
  IMAGE_HEADER_LEN,
  LatencyMeter,
  OnsetDetector,
  percentile,
  Framer,
  floatToPcm16,
  pcm16ToFloat,
  ProtocolError,
  ReplyPlayer,
  Resampler,
  scaledSize,
} from "../src/index.ts";
import type { AgentConnection, AudioSink, Frame } from "../src/index.ts";

function outputFrame(gen: number, chunk: number, seq: number, last: boolean, samples: number): Uint8Array {
  const out = new Uint8Array(24 + samples * 2);
  const v = new DataView(out.buffer);
  v.setUint8(0, 2);
  v.setUint8(1, last ? 1 : 0);
  v.setUint16(2, 1);
  v.setUint32(4, seq);
  v.setBigUint64(8, BigInt(gen));
  v.setBigUint64(16, BigInt(chunk));
  return out;
}

test("input frames use the runtime's 8-byte big-endian header", () => {
  const f = encodeAudioFrame(258, 0x01020304, new Uint8Array([9, 8]));
  assert.deepEqual([...f], [1, 0, 1, 2, 1, 2, 3, 4, 9, 8]);
  assert.throws(() => encodeAudioFrame(1, 0, new Uint8Array()), ProtocolError);
  assert.throws(() => encodeAudioFrame(0, 1, new Uint8Array()), ProtocolError);
});

test("output frames decode and malformed ones are refused", () => {
  const a = decodeOutputAudio(outputFrame(7, 3, 12, true, 2));
  assert.deepEqual({ ...a, data: a.data.length }, {
    binaryId: 1,
    seq: 12,
    generation: 7,
    chunkSeq: 3,
    last: true,
    data: 4,
  });
  assert.throws(() => decodeOutputAudio(new Uint8Array(10)), /shorter/);
  const bad = outputFrame(1, 1, 1, false, 0);
  bad[1] = 4;
  assert.throws(() => decodeOutputAudio(bad), /reserved/);
  const zero = outputFrame(1, 1, 0, false, 0);
  assert.throws(() => decodeOutputAudio(zero), /start at 1/);
});

test("pcm conversion round-trips and clips", () => {
  const pcm = floatToPcm16(Float32Array.from([0, 1, -1, 2, -2, 0.5]));
  const back = pcm16ToFloat(pcm);
  assert.equal(back[1], 0x7fff / 0x8000);
  assert.equal(back[2], -1);
  assert.equal(back[3], back[1]);
  assert.ok(Math.abs((back[5] ?? 0) - 0.5) < 1e-4);
  assert.throws(() => pcm16ToFloat(new Uint8Array(3)), ProtocolError);
});

test("the resampler is seamless across pieces and keeps the tone", () => {
  const rate = 48_000;
  const sine = Float32Array.from({ length: rate }, (_, i) => Math.sin((2 * Math.PI * 440 * i) / rate));
  const whole = new Resampler(rate, 16_000).process(sine);
  const r = new Resampler(rate, 16_000);
  const parts: number[] = [];
  for (let i = 0; i < sine.length; i += 128) {
    parts.push(...r.process(sine.subarray(i, i + 128)));
  }
  assert.ok(Math.abs(whole.length - 16_000) <= 1, `${whole.length}`);
  assert.equal(parts.length, whole.length);
  for (let i = 0; i < whole.length; i++) {
    assert.ok(Math.abs((parts[i] ?? 0) - (whole[i] ?? 0)) < 1e-6, `sample ${i}`);
  }
  // Zero crossings of a 440 Hz tone over one second: 880, give or take one.
  let crossings = 0;
  for (let i = 1; i < whole.length; i++) {
    if (((whole[i - 1] ?? 0) < 0) !== ((whole[i] ?? 0) < 0)) crossings++;
  }
  assert.ok(Math.abs(crossings - 880) <= 2, `${crossings}`);
  // Upsampling works too.
  assert.ok(Math.abs(new Resampler(16_000, 24_000).process(new Float32Array(1600)).length - 2400) <= 1);
});

test("the framer emits whole frames only", () => {
  const f = new Framer(320);
  assert.equal(f.push(new Float32Array(300)).length, 0);
  const out = f.push(new Float32Array(700));
  assert.deepEqual(out.map((x) => x.length), [320, 320, 320]);
  assert.equal(f.push(new Float32Array(279)).length, 0); // 40 left over + 279
  assert.equal(f.push(new Float32Array(1)).length, 1);
});

class FakeSink implements AudioSink {
  currentTime = 0;
  played: Array<{ at: number; seconds: number; stopped: boolean }> = [];
  play(samples: Float32Array, rate: number, at: number) {
    const entry = { at, seconds: samples.length / rate, stopped: false };
    this.played.push(entry);
    return { stop: () => (entry.stopped = true) };
  }
}

function audio(gen: number, chunk: number, seq: number, last: boolean, samples: number): Frame {
  return { type: "output.audio", payload: decodeOutputAudio(outputFrame(gen, chunk, seq, last, samples)) };
}

function delta(gen: number, chunk: number): Frame {
  return {
    type: "output.delta",
    v: "1.0",
    session_id: "s",
    attachment_epoch: 1,
    server_seq: chunk,
    payload: { output_id: `out_${gen}`, generation: gen, context_version: 1, chunk_seq: chunk, text: "x" },
  };
}

test("chunks are acknowledged only after their audio has played", () => {
  const sink = new FakeSink();
  const acks: string[] = [];
  const p = new ReplyPlayer(sink, 1000, (id, g, s, e) => acks.push(`${id}/${g}:${s}-${e}`), { leadSeconds: 0 });
  p.handle(audio(1, 1, 1, false, 500));
  p.handle(audio(1, 1, 2, true, 500));
  p.handle(audio(1, 2, 3, true, 250));
  p.handle(audio(1, 3, 4, true, 0)); // a silent last chunk
  assert.deepEqual(sink.played.map((x) => [x.at, x.seconds]), [[0, 0.5], [0.5, 0.5], [1, 0.25]]);
  sink.currentTime = 1.1;
  p.tick();
  assert.deepEqual(acks, [], "no ack before the output ID is known");
  p.handle(delta(1, 1));
  p.tick();
  assert.deepEqual(acks, ["out_1/1:1-1"]);
  sink.currentTime = 1.25;
  p.tick();
  assert.deepEqual(acks, ["out_1/1:1-1", "out_1/1:2-3"]);
  assert.equal(p.buffered, 0);
});

test("invalidation and newer generations stop older audio, which is never acknowledged", () => {
  const sink = new FakeSink();
  const acks: string[] = [];
  const p = new ReplyPlayer(sink, 1000, (id, g, s, e) => acks.push(`${id}/${g}:${s}-${e}`), { leadSeconds: 0 });
  p.handle(delta(1, 1));
  p.handle(audio(1, 1, 1, true, 1000));
  p.handle(audio(1, 2, 2, true, 1000));
  sink.currentTime = 1.2;
  p.tick();
  assert.deepEqual(acks, ["out_1/1:1-1"]);
  p.handle({
    type: "output.invalidated",
    v: "1.0",
    session_id: "s",
    attachment_epoch: 1,
    server_seq: 9,
    payload: { generation: 1, next_generation: 2, reason: "barge_in" },
  });
  assert.deepEqual(sink.played.map((x) => x.stopped), [true, true]);
  sink.currentTime = 5;
  p.tick();
  assert.deepEqual(acks, ["out_1/1:1-1"]);
  // Late audio of the closed generation is dropped; generation 3 replaces 2 at once.
  p.handle(audio(1, 3, 3, true, 100));
  p.handle(audio(2, 1, 1, true, 100));
  p.handle(audio(3, 1, 1, true, 100));
  assert.equal(sink.played.length, 4);
  assert.deepEqual(sink.played.map((x) => x.stopped), [true, true, true, false]);
  // A reply that starts late begins at now, not in the past.
  assert.equal(sink.played[3]?.at, 5);
});

test("camera stills use the runtime's 16-byte header with a u64 capture time", () => {
  const f = encodeImageFrame(258, 0x01020304, 2 ** 40 + 5, new Uint8Array([0xff, 0xd8]));
  assert.deepEqual([...f], [3, 0, 1, 2, 1, 2, 3, 4, 0, 0, 1, 0, 0, 0, 0, 5, 0xff, 0xd8]);
  assert.equal(IMAGE_HEADER_LEN, 16);
  assert.throws(() => encodeImageFrame(1, 0, 0, new Uint8Array()), ProtocolError);
  assert.throws(() => encodeImageFrame(0, 1, 0, new Uint8Array()), ProtocolError);
  assert.throws(() => encodeImageFrame(1, 1, -1, new Uint8Array()), ProtocolError);
});

test("stills are scaled down to the widest allowed size, keeping their aspect", () => {
  assert.deepEqual(scaledSize(1280, 720, 640), { width: 640, height: 360 });
  assert.deepEqual(scaledSize(320, 240, 640), { width: 320, height: 240 });
  assert.deepEqual(scaledSize(0, 0, 640), { width: 0, height: 0 });
});

test("the camera sampler sends stills, skips empty or oversized ones, and stops on close", async () => {
  const sent: Uint8Array[] = [];
  const commands: string[] = [];
  const conn = {
    limits: { max_image_bytes: 1_000 },
    _elapsedMs: () => 42,
    _sendBinary: (b: Uint8Array) => sent.push(b),
    _command: (kind: string) => (commands.push(kind), "cmd_1"),
  } as unknown as AgentConnection;
  const track = new CameraTrack(conn, "camera", 2, "jpeg");
  const stills: Array<Uint8Array | null> = [new Uint8Array(100).fill(1), null, new Uint8Array(2_000)];
  let stopped = false;
  const camera = new Camera(track, async () => stills.shift() ?? null, 1, () => (stopped = true));
  assert.equal(await camera.sample(), true);
  assert.equal(await camera.sample(), false); // no frame yet
  assert.equal(await camera.sample(), false); // larger than max_image_bytes
  assert.deepEqual([camera.sent, camera.skipped], [1, 2]);
  assert.equal(sent.length, 1);
  const header = new DataView(sent[0]!.buffer);
  assert.deepEqual([header.getUint8(0), header.getUint16(2), header.getUint32(4)], [3, 2, 1]);
  assert.equal(header.getBigUint64(8), 42n);
  camera.close();
  assert.ok(stopped && track.closed);
  assert.deepEqual(commands, ["track.close"]);
  assert.equal(await camera.sample(), false);
  assert.throws(() => new Camera(track, async () => null, 0), RangeError);
});

test("percentiles use nearest rank", () => {
  assert.equal(percentile([], 50), null);
  assert.equal(percentile([30, 10, 20], 50), 20);
  assert.equal(percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 95), 10);
  assert.equal(percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 90), 9);
});

test("the latency meter times interrupts, barge-ins and first output from the page's view", () => {
  let now = 0;
  const m = new LatencyMeter(() => now);
  const delta = (generation: number): Frame => ({
    type: "output.delta",
    payload: { output_id: `out_${generation}`, generation, context_version: 1, chunk_seq: 1, text: "x" },
  } as Frame);
  const audio = (generation: number, bytes = 4): Frame => ({
    type: "output.audio",
    payload: { binaryId: 1, seq: 1, generation, chunkSeq: 1, last: bytes === 0, data: new Uint8Array(bytes) },
  });
  const invalidated = (generation: number, reason: string): Frame => ({
    type: "output.invalidated",
    payload: { generation, next_generation: generation + 1, reason },
  } as Frame);

  m.turnSent(); // typed turn at 0
  now = 300;
  m.observe(delta(1));
  now = 450;
  m.observe(audio(1, 0)); // an empty final frame is not sound
  now = 500;
  m.observe(audio(1));
  m.speechOnset(false); // not audible yet in the caller's view: ignored
  now = 900;
  m.speechOnset(true); // the user talks over the reply
  now = 1_000;
  m.speechOnset(true); // still the same onset
  now = 1_180;
  m.observe(invalidated(1, "barge_in"));
  now = 2_000;
  m.observe({ type: "input.speech", payload: { track_id: "mic", state: "ended", start_us: 0, end_us: 1 } } as Frame);
  now = 2_700;
  m.observe(audio(2));
  now = 3_000;
  m.interruptSent();
  now = 3_040;
  m.observe(invalidated(2, "user_interrupt"));

  const s = m.samples();
  assert.deepEqual(s.typed_to_first_output, [300]);
  assert.deepEqual(s.typed_to_first_audio, [500]);
  assert.deepEqual(s.barge_in_to_invalidation, [280]);
  assert.deepEqual(s.barge_in_to_next_output, [1_520]);
  assert.deepEqual(s.speech_end_to_first_audio, [700]);
  assert.deepEqual(s.interrupt_to_invalidation, [40]);
  assert.deepEqual(m.summary().interrupt_to_invalidation, { count: 1, p50: 40, p95: 40, max: 40 });
});

test("the onset detector fires once per loud run", () => {
  const d = new OnsetDetector(0.1, 2, 3);
  const loud = new Float32Array(320).fill(0.5);
  const quiet = new Float32Array(320);
  const fired = [loud, loud, loud, quiet, loud, loud, quiet, quiet, quiet, loud, loud].map((f) => d.push(f));
  assert.deepEqual(fired, [false, true, false, false, false, false, false, false, false, false, true]);
});

test("world frames use the runtime's 36-byte big-endian header", () => {
  // The same bytes `semafore_protocol::binary::encode_world` produces.
  const bytes = new Uint8Array([
    4, 0, 0, 2, // kind, reserved, binary_id
    0, 0, 0, 0, 0, 0, 0, 3, // episode
    0, 0, 0, 0, 0, 1, 0x11, 0x70, // seq 70000
    0, 0, 0, 0, 0, 0, 0, 9, // action_seq
    0, 0, 0, 0, 0, 0, 0x11, 0xd7, // pts_ms 4567
    1, 2, 3,
  ]);
  const f = decodeWorldFrame(bytes);
  assert.deepEqual(
    { ...f, data: [...f.data] },
    { binaryId: 2, episode: 3, seq: 70000, actionSeq: 9, ptsMs: 4567, data: [1, 2, 3] },
  );
  assert.deepEqual(encodeWorldFrame(f), bytes);
  const none = encodeWorldFrame({ ...f, actionSeq: undefined });
  assert.equal(decodeWorldFrame(none).actionSeq, undefined);
  assert.throws(() => decodeWorldFrame(bytes.subarray(0, 35)), ProtocolError);
  const zero = bytes.slice();
  zero.fill(0, 12, 20);
  assert.throws(() => decodeWorldFrame(zero), ProtocolError);
  const reserved = bytes.slice();
  reserved[1] = 1;
  assert.throws(() => decodeWorldFrame(reserved), ProtocolError);
});
