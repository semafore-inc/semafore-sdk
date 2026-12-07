/**
 * The WebRTC attachment against fake WebSocket and RTCPeerConnection classes (Node has no
 * WebRTC). The real path, against the Rust runtime's str0m peer, is checked in a browser.
 */

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  connectAgentWebRtc,
  dataChannelTransport,
  ProtocolError,
  parseSignal,
  RuntimeRefused,
  rgb24ToRgba,
  signalUrl,
} from "../src/index.ts";
import { fakes, type Script } from "./webrtc_fakes.ts";

const OK: Script = { answer: "ok", welcome: "ok", open: true };

test("the signaling URL is the agent's origin with path /signal", () => {
  assert.equal(signalUrl("ws://127.0.0.1:8765/agent"), "ws://127.0.0.1:8765/signal");
  assert.equal(signalUrl("wss://a.example/x/y?q=1"), "wss://a.example/signal?q=1");
  assert.throws(() => signalUrl("http://a.example/"), ProtocolError);
  assert.throws(() => parseSignal("nope"), ProtocolError);
  assert.throws(() => parseSignal("3"), ProtocolError);
});

test("a WebRTC attachment signals the offer, negotiates on the control channel and opens the mic track", async () => {
  const f = fakes(OK);
  const mic = { kind: "audio" } as unknown as MediaStreamTrack;
  const conn = await connectAgentWebRtc("ws://127.0.0.1:8765/agent", {
    optional: ["audio.input", "audio.output", "audio.opus"],
    microphone: mic,
    grant: "g1",
    WebSocket: f.WebSocket,
    RTCPeerConnection: f.RTCPeerConnection,
  });
  const { ws, pc } = f.made;
  assert.equal(ws!.url, "ws://127.0.0.1:8765/signal");
  assert.deepEqual(ws!.protocols, ["sema-grant.g1"]);
  assert.deepEqual(JSON.parse(ws!.sent[0]!), { type: "offer", sdp: "v=0 offer" });
  assert.deepEqual(pc!.remote, { type: "answer", sdp: "v=0 answer" });
  assert.equal(pc!.channel!.label, "control");
  assert.equal(pc!.channel!.binaryType, "arraybuffer");
  assert.deepEqual(pc!.transceivers, [{ what: mic, direction: "sendrecv" }]);
  assert.equal(conn.sessionId, "ses_1");
  assert.ok(conn.remoteAudio !== undefined);

  // runtime.hello went on the data channel, then the mic track was opened as Opus at 48 kHz.
  const sent = pc!.channel!.sent.map((d) => JSON.parse(d as string) as { type: string; payload: Record<string, unknown> });
  assert.equal(sent[0]!.type, "runtime.hello");
  assert.equal(sent[1]!.type, "track.open");
  assert.deepEqual(
    { codec: sent[1]!.payload["codec"], rate: sent[1]!.payload["sample_rate"], track: sent[1]!.payload["track_id"] },
    { codec: "opus", rate: 48_000, track: "mic" },
  );
  assert.equal(conn.microphoneTrack?.codec, "opus");

  // Frames from the runtime arrive on the channel; closing the connection closes everything.
  conn.sendText("hi");
  pc!.channel!.onmessage?.({ data: JSON.stringify({ type: "output.delta", payload: { text: "yo", generation: 1 } }) });
  const frame = await conn.recv();
  assert.equal(frame?.type, "output.delta");
  conn.close();
  assert.ok(pc!.closed);
  assert.equal(ws!.readyState, 3);
  assert.equal(await conn.recv(), null);
});

test("audio is receive-only without a microphone, and absent when not asked for", async () => {
  const a = fakes(OK);
  const c1 = await connectAgentWebRtc("ws://h/agent", {
    optional: ["audio.output"],
    WebSocket: a.WebSocket,
    RTCPeerConnection: a.RTCPeerConnection,
  });
  assert.deepEqual(a.made.pc!.transceivers, [{ what: "audio", direction: "recvonly" }]);
  assert.equal(c1.microphoneTrack, undefined);
  c1.close();

  const b = fakes(OK);
  const c2 = await connectAgentWebRtc("ws://h/agent", { WebSocket: b.WebSocket, RTCPeerConnection: b.RTCPeerConnection });
  assert.deepEqual(b.made.pc!.transceivers, []);
  assert.equal(c2.remoteAudio, undefined);
  c2.close();
});

test("refusals and failures close the peer and the signaling socket", async () => {
  for (const [script, expected] of [
    [{ ...OK, answer: "error" }, /refused WebRTC: no webrtc here/],
    [{ ...OK, answer: "garbage" }, /not JSON/],
    [{ ...OK, welcome: "refuse" }, RuntimeRefused],
    [{ ...OK, open: false }, /timed out waiting for the control channel/],
  ] as const) {
    const f = fakes(script);
    await assert.rejects(
      connectAgentWebRtc("ws://h/agent", {
        timeoutMs: 200,
        WebSocket: f.WebSocket,
        RTCPeerConnection: f.RTCPeerConnection,
      }),
      expected,
    );
    assert.ok(f.made.pc!.closed, `peer left open after ${JSON.stringify(script)}`);
    assert.equal(f.made.ws!.readyState, 3);
  }
});

test("the attachment ends once when the signaling socket closes", () => {
  const ch = { readyState: "open", send() {}, close() {} } as unknown as RTCDataChannel;
  const pc = { connectionState: "connected", close() {} } as unknown as RTCPeerConnection;
  const ws = { readyState: 1, close() {} } as unknown as WebSocket;
  const t = dataChannelTransport(ch, pc, ws);
  const reasons: string[] = [];
  t.onclose = (r) => reasons.push(r);
  assert.ok(t.open);
  ws.onclose!({ code: 1006, reason: "" } as CloseEvent);
  ch.onclose!(new Event("close"));
  assert.deepEqual(reasons, ["signaling closed (1006)"]);
  assert.equal(t.open, false);
});

test("rgb24 world frames expand to opaque RGBA and wrong sizes are refused", () => {
  const rgba = rgb24ToRgba(new Uint8Array([1, 2, 3, 4, 5, 6]), 2, 1);
  assert.deepEqual([...rgba], [1, 2, 3, 255, 4, 5, 6, 255]);
  assert.throws(() => rgb24ToRgba(new Uint8Array(5), 2, 1), ProtocolError);
});
