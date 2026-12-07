/** Hosted WebRTC sessions: gateway admission, TURN configuration and resume (ADR-078). */

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  AdmissionRefused,
  admitWebRtc,
  connectHostedWebRtc,
  gatewayOrigin,
  ProtocolError,
  resumeHostedWebRtc,
} from "../src/index.ts";
import type { FetchLike } from "../src/index.ts";
import { fakes } from "./webrtc_fakes.ts";

const GATEWAY = "http://127.0.0.1:18080";
const SID = "0123456789abcdef0123456789abcdef";
const SG = `sg_${"a".repeat(64)}`;
const RS1 = `rs_${"1".repeat(64)}`;
const RS2 = `rs_${"2".repeat(64)}`;
const WA = `wa_${"b".repeat(64)}`;
const TURN = { urls: ["turn:turn.semafore.app:3478?transport=udp"], username: "u", credential: "c" };

function admission(grant: string | null = RS1, session = SID): Record<string, unknown> {
  return {
    session_id: session,
    signaling_url: `/v1/apps/demo/webrtc-sessions/${session}/signaling`,
    attach_ticket: WA,
    attach_expires_at: "2026-12-06T12:00:00Z",
    ice_configuration: { iceServers: [TURN], iceTransportPolicy: "relay" },
    max_duration_s: 600,
    ...(grant !== null ? { resume_grant: grant } : {}),
  };
}

type Call = { url: string; auth: string | null; credentials: unknown; cache: unknown };

/** A fetch that answers from a queue and records the requests. */
function gateway(...replies: Array<[number, unknown]>): { fetch: FetchLike; calls: Call[] } {
  const calls: Call[] = [];
  const fetch: FetchLike = async (input, init) => {
    calls.push({
      url: String(input),
      auth: new Headers(init?.headers).get("Authorization"),
      credentials: init?.credentials,
      cache: init?.cache,
    });
    const next = replies.shift();
    assert.ok(next, `unexpected request ${String(input)}`);
    const [status, body] = next;
    return new Response(typeof body === "string" ? body : JSON.stringify(body), { status });
  };
  return { fetch, calls };
}

test("only HTTPS gateways, or HTTP on numeric loopback, are accepted", () => {
  assert.equal(gatewayOrigin("https://api.semafore.app").origin, "https://api.semafore.app");
  assert.equal(gatewayOrigin("http://127.0.0.1:18080").origin, "http://127.0.0.1:18080");
  for (const bad of ["http://api.semafore.app", "http://localhost:1", "https://a.example/path", "https://u:p@a.example"]) {
    assert.throws(() => gatewayOrigin(bad), ProtocolError, bad);
  }
});

test("admission posts the grant as a bearer, without cookies, and returns the TURN configuration", async () => {
  const g = gateway([201, admission()]);
  const a = await admitWebRtc({ gateway: GATEWAY, app: "demo", fetch: g.fetch }, { grant: SG });
  assert.deepEqual(g.calls, [
    { url: `${GATEWAY}/v1/apps/demo/webrtc-sessions`, auth: `Bearer ${SG}`, credentials: "omit", cache: "no-store" },
  ]);
  assert.equal(a.signalingUrl, `ws://127.0.0.1:18080/v1/apps/demo/webrtc-sessions/${SID}/signaling`);
  assert.deepEqual(a.rtc, { iceServers: [TURN], iceTransportPolicy: "relay" });
  assert.equal(a.resumeGrant, RS1);
  assert.equal(a.maxDurationS, 600);
});

test("malformed credentials are refused before any request, and malformed replies after", async () => {
  const g = gateway();
  const t = { gateway: GATEWAY, app: "demo", fetch: g.fetch };
  await assert.rejects(admitWebRtc(t, { grant: "sg_short" }), ProtocolError);
  await assert.rejects(admitWebRtc({ ...t, app: "Bad_App" }, { grant: SG }), ProtocolError);
  await assert.rejects(admitWebRtc(t, { sessionId: "nope", resumeGrant: RS1 }), ProtocolError);
  assert.equal(g.calls.length, 0);
  for (const [reply, why] of [
    [{ ...admission(), signaling_url: "/elsewhere" }, /signaling_url/],
    [{ ...admission(), attach_ticket: "wa_x" }, /attach_ticket/],
    [{ ...admission(), ice_configuration: {} }, /ice_configuration/],
    [{ ...admission(), resume_grant: "rs_x" }, /resume_grant/],
  ] as const) {
    await assert.rejects(admitWebRtc({ ...t, fetch: gateway([201, reply]).fetch }, { grant: SG }), why);
  }
  // A resume must answer for the same session and rotate the grant.
  const other = "f".repeat(32);
  await assert.rejects(
    admitWebRtc({ ...t, fetch: gateway([201, admission(RS2, other)]).fetch }, { sessionId: SID, resumeGrant: RS1 }),
    /another session/,
  );
  await assert.rejects(
    admitWebRtc({ ...t, fetch: gateway([201, admission(null)]).fetch }, { sessionId: SID, resumeGrant: RS1 }),
    /rotate/,
  );
});

test("refusals carry the status, and capacity refusals say when to retry", async () => {
  const t = { gateway: GATEWAY, app: "demo" };
  const busy = { ok: false, code: "capacity_warming", retry_after_seconds: 7, session_id: SID };
  await assert.rejects(admitWebRtc({ ...t, fetch: gateway([503, busy]).fetch }, { grant: SG }), (e: unknown) => {
    assert.ok(e instanceof AdmissionRefused);
    assert.deepEqual([e.status, e.code, e.retryAfterSeconds, e.sessionId, e.stateLost], [503, "capacity_warming", 7, SID, false]);
    return true;
  });
  await assert.rejects(admitWebRtc({ ...t, fetch: gateway([401, "unauthorized"]).fetch }, { grant: SG }), (e: unknown) => {
    assert.ok(e instanceof AdmissionRefused && e.status === 401 && e.code === undefined);
    return true;
  });
});

test("a hosted session attaches with the ticket and TURN, then resumes with continued state and replay", async () => {
  const first = fakes({ answer: "ok", welcome: "ok", open: true });
  const g = gateway([201, admission(RS1)]);
  const mic = { kind: "audio" } as unknown as MediaStreamTrack;
  const opts = {
    optional: ["audio.input", "audio.output", "audio.opus", "world.stream"],
    microphone: mic,
    WebSocket: first.WebSocket,
    RTCPeerConnection: first.RTCPeerConnection,
  };
  const conn = await connectHostedWebRtc({ gateway: GATEWAY, app: "demo", grant: SG, fetch: g.fetch, ...opts });
  assert.equal(first.made.ws!.url, `ws://127.0.0.1:18080/v1/apps/demo/webrtc-sessions/${SID}/signaling`);
  assert.deepEqual(first.made.ws!.protocols, [`sema-attach.${WA}`]);
  assert.deepEqual(first.made.pc!.config, { iceServers: [TURN], iceTransportPolicy: "relay" });
  assert.deepEqual(conn.hosted, { gateway: GATEWAY, app: "demo", sessionId: SID, resumeGrant: RS1, maxDurationS: 600 });

  // Some traffic before the transport is lost: commands, an observation, a world action.
  conn.sendText("hello");
  conn.worldAction({ dx: 1 });
  conn.interrupt();
  first.made.pc!.channel!.onmessage?.({ data: JSON.stringify({ type: "task.status", server_seq: 41, payload: {} }) });
  await conn.recv();
  assert.equal(conn.lastServerSeq, 41);

  // The runtime has not detached the old attachment yet: 409, then the resume succeeds.
  const second = fakes({ answer: "ok", welcome: "ok", open: true, epoch: 2 });
  const r = gateway([409, "not detached"], [201, admission(RS2)]);
  const resumed = await resumeHostedWebRtc(conn, {
    ...opts,
    WebSocket: second.WebSocket,
    RTCPeerConnection: second.RTCPeerConnection,
    fetch: r.fetch,
  });
  assert.ok(first.made.pc!.closed, "the old peer is closed before resuming");
  assert.deepEqual(
    r.calls.map((c) => [c.url, c.auth]),
    [
      [`${GATEWAY}/v1/apps/demo/webrtc-sessions/${SID}/resume`, `Bearer ${RS1}`],
      [`${GATEWAY}/v1/apps/demo/webrtc-sessions/${SID}/resume`, `Bearer ${RS1}`],
    ],
  );
  assert.equal(resumed.attachmentEpoch, 2);
  assert.equal(resumed.hosted?.resumeGrant, RS2, "the grant rotates");

  const sent = second.made.pc!.channel!.sent.map((d) => JSON.parse(d as string) as Record<string, unknown>);
  const body = (i: number) => [sent[i]!["type"], sent[i]!["command_id"], sent[i]!["payload"]];
  assert.equal(sent[0]!["type"], "runtime.hello");
  // The old mic track is reopened under a fresh binary ID, then the missed events are asked for.
  // Command IDs continue after cmd_1 (old track.open) and cmd_2 (interrupt).
  assert.deepEqual(body(1), ["track.close", "cmd_3", { track_id: "mic" }]);
  assert.deepEqual(body(2)[0], "track.open");
  assert.deepEqual((body(2)[2] as Record<string, unknown>)["binary_id"], 2);
  assert.deepEqual(body(3), ["runtime.replay", "cmd_5", { after_server_seq: 41 }]);

  // Observation and world-action sequences continue too.
  resumed.sendText("again");
  assert.equal(resumed.worldAction({ dx: 0 }), 2);
  const later = second.made.pc!.channel!.sent.slice(4).map((d) => JSON.parse(d as string) as { payload: Record<string, unknown> });
  assert.equal(later[0]!.payload["track_seq"], 2);
  assert.equal(later[1]!.payload["action_seq"], 2);
  resumed.close();
});

test("a resume stops at a spent grant or lost state, and gives up on 409 after the window", async () => {
  const f = fakes({ answer: "ok", welcome: "ok", open: true });
  const conn = await connectHostedWebRtc({
    gateway: GATEWAY,
    app: "demo",
    grant: SG,
    fetch: gateway([201, admission(RS1)]).fetch,
    WebSocket: f.WebSocket,
    RTCPeerConnection: f.RTCPeerConnection,
  });
  for (const [status, lost] of [
    [410, true],
    [401, false],
  ] as const) {
    const r = gateway([status, "no"]);
    await assert.rejects(resumeHostedWebRtc(conn, { fetch: r.fetch }), (e: unknown) => {
      assert.ok(e instanceof AdmissionRefused && e.status === status && e.stateLost === lost);
      return true;
    });
    assert.equal(r.calls.length, 1, "no retry");
  }
  const busy = gateway(...Array.from({ length: 50 }, () => [409, "not detached"] as [number, unknown]));
  await assert.rejects(resumeHostedWebRtc(conn, { fetch: busy.fetch, retryForMs: 600 }), (e: unknown) => {
    assert.ok(e instanceof AdmissionRefused && e.status === 409);
    return true;
  });
  assert.ok(busy.calls.length >= 2 && busy.calls.length <= 4, `${busy.calls.length} attempts`);

  const direct = fakes({ answer: "ok", welcome: "ok", open: true });
  const { connectAgentWebRtc } = await import("../src/index.ts");
  const plain = await connectAgentWebRtc("ws://h/agent", { WebSocket: direct.WebSocket, RTCPeerConnection: direct.RTCPeerConnection });
  await assert.rejects(resumeHostedWebRtc(plain), /not admitted with a resume grant/);
});
