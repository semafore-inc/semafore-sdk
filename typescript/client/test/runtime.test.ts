/**
 * The client against the real Rust runtime: a scripted realtime agent served by
 * `fixture_agent.py` through the SDK's Python package (`sdk/python/.venv`).
 */

import assert from "node:assert/strict";
import { type ChildProcess, spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { createInterface } from "node:readline";
import { after, before, test } from "node:test";
import { fileURLToPath } from "node:url";
import { type AgentConnection, connectAgent, type Frame, ReplyPlayer, RuntimeRefused } from "../src/index.ts";
import type { AudioSink, DecodedAudio, PacketDecoder } from "../src/index.ts";

const python = fileURLToPath(new URL("../../../python/.venv/bin/python", import.meta.url));
const fixture = fileURLToPath(new URL("./fixture_agent.py", import.meta.url));
const AUDIO = { optional: ["audio.input", "audio.output", "playback.ack"] };

let agent: ChildProcess | undefined;
let url = "";

before(async () => {
  assert.ok(existsSync(python), "build the Python SDK first: make sdk-py-test");
  agent = spawn(python, [fixture], { stdio: ["pipe", "pipe", "inherit"] });
  const lines = createInterface({ input: agent.stdout! });
  url = await new Promise<string>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("fixture agent did not start")), 15_000);
    lines.once("line", (line) => {
      clearTimeout(timer);
      resolve(line.trim());
    });
    agent!.once("exit", (code) => reject(new Error(`fixture agent exited (${code})`)));
  });
});

after(() => {
  agent?.stdin?.end();
  agent?.kill();
});

// The fixture's realtime model is one scripted instance shared by every session, so its replies
// are used in test order: "Hello from the agent.", "I heard you speak.", 40 slow words, then
// "Opus reply here." (the camera test uses no model).

/** A sink on a manual clock: playback is instant, so every chunk counts as heard on tick. */
class InstantSink implements AudioSink {
  currentTime = 0;
  seconds = 0;
  play(samples: Float32Array, rate: number) {
    this.seconds += samples.length / rate;
    return { stop() {} };
  }
}

async function next(conn: AgentConnection, ms = 5_000): Promise<Frame> {
  const f = await Promise.race([
    conn.recv(),
    new Promise<null>((_, reject) => setTimeout(() => reject(new Error("timed out waiting for a frame")), ms)),
  ]);
  assert.ok(f, "connection closed");
  if (f.type === "runtime.error") {
    throw new RuntimeRefused(f.payload);
  }
  return f;
}

/** Collects one spoken reply: text, audio seconds, and the acknowledged range. */
async function spokenReply(conn: AgentConnection, sink: InstantSink, player: ReplyPlayer, seen: Frame[] = []) {
  let text = "";
  let last: number | undefined;
  const ended = new Set<number>();
  while (last === undefined || ended.size < last) {
    const f = await next(conn);
    seen.push(f);
    player.handle(f);
    if (f.type === "output.delta") text += f.payload.text;
    if (f.type === "output.completed") last = f.payload.last_chunk_seq;
    if (f.type === "output.audio" && f.payload.last) ended.add(f.payload.chunkSeq);
  }
  sink.currentTime = 1e9;
  player.tick();
  return { text, seconds: sink.seconds, last };
}

test("an unknown required feature is refused with a typed error", async () => {
  await assert.rejects(
    connectAgent(url, { required: ["text.control", "teleport"] }),
    (e: unknown) => e instanceof RuntimeRefused && e.code.length > 0,
  );
});

test("a forged action decision is refused on the wire", async () => {
  const conn = await connectAgent(url, { optional: ["action.proposal"] });
  try {
    assert.ok(conn.features.includes("action.proposal"));
    const id = conn.decide("sfd1.fixture.e30.AAAA");
    assert.match(id, /^cmd_/);
    await assert.rejects(
      async () => {
        for (;;) await next(conn);
      },
      (e: unknown) => e instanceof RuntimeRefused && e.code === "invalid_decision",
    );
  } finally {
    conn.close();
  }
});

test("a typed turn is answered in text and audio, and the reply is acknowledged as played", async () => {
  const conn = await connectAgent(url, AUDIO);
  try {
    assert.ok(conn.has("audio.output") && conn.has("playback.ack"));
    assert.equal(conn.audioOutput?.codec, "pcm_s16le");
    assert.equal(conn.audioOutput?.sample_rate, 24_000);
    const sink = new InstantSink();
    const acks: Array<[number, number]> = [];
    const player = new ReplyPlayer(sink, 24_000, (id, g, s, e) => {
      acks.push([s, e]);
      conn.ackPlayed(id, g, s, e);
    });
    conn.sendText("hello");
    const r = await spokenReply(conn, sink, player);
    assert.equal(r.text, "Hello from the agent.");
    assert.ok(Math.abs(r.seconds - 0.24) < 0.01, `${r.seconds} s of audio`); // 4 words × 60 ms
    assert.deepEqual(acks, [[1, r.last]]);
  } finally {
    conn.close();
  }
});

test("a spoken turn from the microphone track is heard and answered", async () => {
  const conn = await connectAgent(url, AUDIO);
  try {
    const track = conn.openAudio("mic", { sampleRate: 16_000 });
    const rate = 16_000;
    const frame = rate / 50; // 20 ms
    let n = 0;
    // 0.6 s of a 300 Hz tone (the energy detector's speech), then 1 s of silence.
    for (let f = 0; f < 80; f++) {
      const samples = new Float32Array(frame);
      if (f < 30) {
        for (let i = 0; i < frame; i++, n++) samples[i] = 0.3 * Math.sin((2 * Math.PI * 300 * n) / rate);
      }
      track.sendFloat(samples);
    }
    const sink = new InstantSink();
    const player = ReplyPlayer.for(conn, sink);
    const seen: Frame[] = [];
    const r = await spokenReply(conn, sink, player, seen);
    const speech = seen.filter((f) => f.type === "input.speech").map((f) => f.payload.state);
    assert.deepEqual(speech.slice(0, 2), ["started", "ended"]);
    assert.equal(r.text, "I heard you speak.");
    assert.ok(r.seconds > 0);
    track.close();
  } finally {
    conn.close();
  }
});

test("an interrupt cuts a long reply mid-way and the player stops its audio", async () => {
  const conn = await connectAgent(url, AUDIO);
  try {
    const stopped: number[] = [];
    const sink: AudioSink = {
      currentTime: 0,
      play: () => {
        const id = stopped.length;
        stopped.push(0);
        return { stop: () => (stopped[id] = 1) };
      },
    };
    const player = ReplyPlayer.for(conn, sink);
    conn.sendText("tell me something long");
    let generation = 0;
    let audioFrames = 0;
    while (audioFrames < 3) {
      const f = await next(conn);
      player.handle(f);
      if (f.type === "output.delta") generation = f.payload.generation;
      if (f.type === "output.audio") audioFrames++;
    }
    const started = Date.now();
    conn.interrupt(generation);
    for (;;) {
      const f = await next(conn);
      player.handle(f);
      if (f.type === "output.invalidated") {
        assert.equal(f.payload.generation, generation);
        assert.ok(f.payload.next_generation > generation);
        assert.ok((f.payload.last_sent_chunk_seq ?? 0) < 4, "cut well before the 4 s reply ended");
        break;
      }
    }
    assert.ok(Date.now() - started < 1_000, "invalidation arrives promptly");
    assert.ok(stopped.length > 0 && stopped.every((s) => s === 1), "every scheduled source stopped");
    assert.ok(conn.generation > generation);
  } finally {
    conn.close();
  }
});

test("a camera still reaches agent code, which reads it in a fenced task", async () => {
  const conn = await connectAgent(url, { required: ["text.control", "video.input"], optional: ["task.status"] });
  try {
    assert.equal(conn.limits["max_image_bytes"], 256 * 1024);
    const camera = conn.openCamera("camera");
    const opened = await next(conn);
    assert.equal(opened.type, "command.ack");
    // A 40 KB still: larger than any control frame, within max_image_bytes.
    const still = new Uint8Array(40_000).fill(7);
    still.set([0xff, 0xd8, 0xff, 0xe0]);
    camera.sendImage(still);
    for (;;) {
      const f = await next(conn);
      const task = f.payload as { name?: string; state?: string; deps?: unknown };
      if (f.type === "task.status" && task.name?.endsWith("describe")) {
        assert.notEqual(task.state, "failed", JSON.stringify(task));
        if (task.state === "accepted") {
          assert.deepEqual(task.deps, [{ key: "obs.camera", version: 1 }]);
          break;
        }
      }
    }
    // A still in the wrong format is refused without ending the session.
    camera.sendImage(new Uint8Array([1, 2, 3]));
    const refused = await conn.recv();
    assert.equal(refused?.type, "runtime.error");
    assert.equal((refused?.payload as { code: string }).code, "invalid_track");
    assert.throws(() => camera.sendImage(new Uint8Array(300 * 1024)), /max_image_bytes/);
  } finally {
    conn.close();
  }
});

test("with audio.opus the reply arrives as Opus packets, decoded in order and acknowledged", async () => {
  const conn = await connectAgent(url, { optional: [...AUDIO.optional, "audio.opus"] });
  try {
    assert.ok(conn.has("audio.opus"));
    assert.equal(conn.audioOutput?.codec, "opus");
    const rate = conn.audioOutput?.sample_rate ?? 0;
    assert.equal(rate, 24_000);
    // Node has no WebCodecs: stand in for the decoder, 40 ms per packet as the runtime sends.
    const packets: number[] = [];
    const decoder: PacketDecoder = {
      async decode(packet: Uint8Array): Promise<DecodedAudio> {
        packets.push(packet.length);
        return { samples: new Float32Array((rate * 40) / 1000), sampleRate: rate };
      },
      close() {},
    };
    const sink = new InstantSink();
    const acks: Array<[number, number]> = [];
    const ack = new ReplyPlayer(
      sink,
      rate,
      (id, g, s, e) => {
        acks.push([s, e]);
        conn.ackPlayed(id, g, s, e);
      },
      { decoder },
    );
    conn.sendText("speak opus");
    let text = "";
    let last: number | undefined;
    const ended = new Set<number>();
    while (last === undefined || ended.size < last) {
      const f = await next(conn);
      ack.handle(f);
      if (f.type === "output.delta") text += f.payload.text;
      if (f.type === "output.completed") last = f.payload.last_chunk_seq;
      if (f.type === "output.audio" && f.payload.last) ended.add(f.payload.chunkSeq);
    }
    await ack.settled();
    sink.currentTime = 1e9;
    ack.tick();
    assert.equal(text, "Opus reply here.");
    assert.ok(packets.length >= 4 && packets.every((n) => n > 0), `packets ${packets.join(",")}`);
    assert.ok(Math.abs(sink.seconds - packets.length * 0.04) < 1e-6);
    assert.deepEqual(acks, [[1, last]]);
  } finally {
    conn.close();
  }
});
