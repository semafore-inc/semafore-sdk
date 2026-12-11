import assert from "node:assert/strict";
import { test } from "node:test";
import { Microphone } from "../src/microphone.ts";
import type { AgentConnection } from "../src/connection.ts";

class Track extends EventTarget {
  readyState = "live";
  stops = 0;
  stop() { this.stops++; this.readyState = "ended"; }
  lost() { this.readyState = "ended"; this.dispatchEvent(new Event("ended")); }
}
class Node {
  port = { onmessage: null as unknown };
  connect() {}
  disconnect() {}
}
class Context {
  state = "running";
  sampleRate = 48_000;
  closes = 0;
  audioWorklet = { addModule: async (_: string) => {} };
  createMediaStreamSource() { return new Node(); }
  async close() { this.closes++; }
  async resume() {}
}
async function fixture(fn: (f: { track: Track; context: Context; conn: AgentConnection; closed: () => number; permission: (p: Promise<unknown>) => void }) => Promise<void>) {
  const descriptors = new Map(["navigator", "AudioContext", "AudioWorkletNode"].map(k => [k, Object.getOwnPropertyDescriptor(globalThis, k)]));
  const track = new Track(); const context = new Context(); let closed = 0;
  const stream = { getTracks: () => [track], getAudioTracks: () => [track] };
  let media: Promise<unknown> = Promise.resolve(stream);
  Object.defineProperty(globalThis, "navigator", { configurable: true, value: { mediaDevices: { getUserMedia: () => media } } });
  Object.defineProperty(globalThis, "AudioContext", { configurable: true, value: class { constructor() { return context; } } });
  Object.defineProperty(globalThis, "AudioWorkletNode", { configurable: true, value: Node });
  const conn = { openAudio: () => ({ close() { closed++; }, sendPcm() {} }) } as unknown as AgentConnection;
  try { await fn({ track, context, conn, closed: () => closed, permission: p => { media = p.then(() => stream); } }); }
  finally { for (const [k, d] of descriptors) { if (d) Object.defineProperty(globalThis, k, d); else Reflect.deleteProperty(globalThis, k); } }
}
test("unexpected device end reports once and releases capture; explicit close is quiet", async () => {
  await fixture(async ({ track, conn, context, closed }) => {
    let ended = 0; const mic = await Microphone.open(conn, { codec: "pcm_s16le", onEnded: () => ended++ });
    track.lost(); track.lost(); mic.close();
    assert.equal(ended, 1); assert.equal(track.stops, 1); assert.equal(closed(), 1); assert.equal(context.closes, 1);
  });
  await fixture(async ({ track, conn }) => {
    let ended = 0; const mic = await Microphone.open(conn, { codec: "pcm_s16le", onEnded: () => ended++ });
    mic.close(); mic.close(); track.lost(); assert.equal(ended, 0); assert.equal(track.stops, 1);
  });
});
test("abort during pending permission stops late tracks without device-ended callback", async () => {
  await fixture(async ({ track, conn, permission, context }) => {
    let resolve!: () => void; permission(new Promise<void>(r => { resolve = r; }));
    const controller = new AbortController(); let ended = 0;
    const opening = Microphone.open(conn, { codec: "pcm_s16le", signal: controller.signal, onEnded: () => ended++ });
    await Promise.resolve(); await Promise.resolve(); controller.abort(); resolve();
    await assert.rejects(opening, { name: "AbortError" }); assert.equal(track.stops, 1); assert.equal(ended, 0); assert.equal(context.closes, 0);
  });
});
test("abort closes live capture, while setup failure cleans every acquired track", async () => {
  await fixture(async ({ track, conn, closed }) => {
    const controller = new AbortController(); let ended = 0;
    await Microphone.open(conn, { codec: "pcm_s16le", signal: controller.signal, onEnded: () => ended++ });
    controller.abort(); track.lost(); assert.equal(ended, 0); assert.equal(track.stops, 1); assert.equal(closed(), 1);
  });
  await fixture(async ({ track, conn, context }) => {
    context.audioWorklet.addModule = async () => { throw new Error("setup failed"); };
    await assert.rejects(Microphone.open(conn, { codec: "pcm_s16le" }), /setup failed/);
    assert.equal(track.stops, 1); assert.equal(context.closes, 1);
  });
});
