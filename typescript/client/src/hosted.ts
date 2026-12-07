/**
 * WebRTC sessions on Semafore-hosted agents, through the platform gateway (CORE-03c, ADR-078).
 *
 * 1. `POST /v1/apps/{app}/webrtc-sessions` with the session grant from your backend (bearer)
 *    admits the session. The no-store reply holds the signaling path, a one-use attach ticket,
 *    the ICE configuration (the platform's TURN relay) and, for resident apps, a resume grant.
 * 2. The signaling socket opens on the gateway with the reserved `sema-attach.<ticket>`
 *    subprotocol; the gateway proxies it to the agent's declared path (the SDK's `/signal`).
 *    Media flows peer to peer or through the relay, never through the gateway.
 * 3. After a lost transport, `POST .../webrtc-sessions/{session}/resume` with the resume grant
 *    admits the next attachment of the same session (HTTP 409 until the runtime has detached
 *    the old one, 401 for a spent grant, 410 when the session's state is gone). The browser
 *    negotiates a new peer connection; the client then asks for the events it missed.
 */

import { ProtocolError } from "./protocol.ts";
import { attachWebRtc, type HostedSession, type WebRtcConnectOptions, type WebRtcConnection } from "./webrtc.ts";

const SESSION_GRANT = /^sg_[a-f0-9]{64}$/;
const RESUME_GRANT = /^rs_[a-f0-9]{64}$/;
const ATTACH_TICKET = /^wa_[a-f0-9]{64}$/;
const SESSION_ID = /^[a-f0-9]{32}$/;
const APP = /^[a-z0-9-]{1,64}$/;
/** How long a resume keeps retrying HTTP 409 (ADR-077's reconnect window). */
const RESUME_WINDOW_MS = 30_000;
const RESUME_RETRY_MS = 250;

/** The parts of `fetch` the admission uses. */
export type FetchLike = (input: string | URL, init?: RequestInit) => Promise<Response>;

/** The platform refused an admission or resume. */
export class AdmissionRefused extends Error {
  override name = "AdmissionRefused";
  readonly status: number;
  /** Seconds to wait before a new attempt (overload and capacity refusals). */
  readonly retryAfterSeconds: number | undefined;
  /** `overloaded` or `capacity_*` when the platform said why. */
  readonly code: string | undefined;
  /** The session the platform admitted and then refused, as usage lists it. */
  readonly sessionId: string | undefined;

  constructor(status: number, detail: { retryAfterSeconds?: number; code?: string; sessionId?: string } = {}) {
    super(`WebRTC admission returned HTTP ${status}`);
    this.status = status;
    this.retryAfterSeconds = detail.retryAfterSeconds;
    this.code = detail.code;
    this.sessionId = detail.sessionId;
  }

  /** The session's state is gone (HTTP 410): start a new session instead of resuming. */
  get stateLost(): boolean {
    return this.status === 410;
  }
}

/** An admitted, not yet attached session. */
export interface Admission {
  sessionId: string;
  /** Absolute `ws:`/`wss:` URL of the signaling socket on the gateway. */
  signalingUrl: string;
  attachTicket: string;
  /** For `new RTCPeerConnection(...)`: the platform's STUN/TURN servers and policy. */
  rtc: RTCConfiguration;
  maxDurationS: number;
  resumeGrant: string | undefined;
}

export interface HostedTarget {
  /** The gateway origin: `https://…`, or `http://` on a numeric loopback address. */
  gateway: string;
  app: string;
  fetch?: FetchLike;
  signal?: AbortSignal;
}

/** Checks the gateway origin; only HTTPS, or HTTP on a numeric loopback address. */
export function gatewayOrigin(gateway: string): URL {
  const url = new URL(gateway);
  const loopback = /^(127\.\d+\.\d+\.\d+|\[::1\])$/.test(url.hostname);
  if (
    (url.protocol !== "https:" && !(url.protocol === "http:" && loopback)) ||
    url.username !== "" ||
    url.password !== "" ||
    url.href !== `${url.origin}/`
  ) {
    throw new ProtocolError("the gateway must be an HTTPS origin (or HTTP on a numeric loopback address)");
  }
  return url;
}

/**
 * Admits a session (`{grant}`) or the next attachment of one (`{sessionId, resumeGrant}`).
 * Throws {@link AdmissionRefused} for a refusal and `ProtocolError` for a malformed reply.
 */
export async function admitWebRtc(
  target: HostedTarget,
  credential: { grant: string } | { sessionId: string; resumeGrant: string },
): Promise<Admission> {
  const origin = gatewayOrigin(target.gateway);
  if (!APP.test(target.app)) {
    throw new ProtocolError("app names are 1-64 lowercase letters, digits and hyphens");
  }
  const route = `/v1/apps/${target.app}/webrtc-sessions`;
  let path = route;
  let bearer: string;
  let resuming: string | undefined;
  if ("grant" in credential) {
    if (!SESSION_GRANT.test(credential.grant)) {
      throw new ProtocolError("not a session grant (sg_…)");
    }
    bearer = credential.grant;
  } else {
    if (!RESUME_GRANT.test(credential.resumeGrant) || !SESSION_ID.test(credential.sessionId)) {
      throw new ProtocolError("not a resume grant (rs_…) for a platform session ID");
    }
    path = `${route}/${credential.sessionId}/resume`;
    bearer = credential.resumeGrant;
    resuming = credential.sessionId;
  }
  const doFetch = target.fetch ?? (globalThis as { fetch?: FetchLike }).fetch;
  if (doFetch === undefined) {
    throw new ProtocolError("no fetch implementation is available");
  }
  const init: RequestInit = {
    method: "POST",
    headers: { Authorization: `Bearer ${bearer}` },
    credentials: "omit",
    redirect: "error",
    cache: "no-store",
  };
  if (target.signal !== undefined) {
    init.signal = target.signal;
  }
  const response = await doFetch(new URL(path, origin), init);
  if (response.status !== 201) {
    throw new AdmissionRefused(response.status, await refusalDetail(response));
  }
  return parseAdmission(await response.json(), origin, route, resuming);
}

async function refusalDetail(response: Response): Promise<{ retryAfterSeconds?: number; code?: string; sessionId?: string }> {
  if (response.status !== 429 && response.status !== 503) {
    return {};
  }
  // A cross-origin page cannot read Retry-After, so the platform repeats it in the body.
  const detail: { retryAfterSeconds?: number; code?: string; sessionId?: string } = {};
  try {
    const body = (await response.json()) as Record<string, unknown>;
    const after = body["retry_after_seconds"];
    if (typeof after === "number" && Number.isInteger(after) && after > 0 && after <= 3600) {
      detail.retryAfterSeconds = after;
    }
    const code = body["code"];
    if (typeof code === "string" && (code === "overloaded" || /^capacity_[a-z]+$/.test(code))) {
      detail.code = code;
    }
    const session = body["session_id"];
    if (typeof session === "string" && SESSION_ID.test(session)) {
      detail.sessionId = session;
    }
  } catch {
    // Not JSON: the status alone says it.
  }
  return detail;
}

/** Validates an admission reply; anything unexpected is refused rather than guessed at. */
export function parseAdmission(value: unknown, origin: URL, route: string, resuming?: string): Admission {
  const bad = (what: string): never => {
    throw new ProtocolError(`invalid WebRTC admission reply: ${what}`);
  };
  if (typeof value !== "object" || value === null) {
    return bad("not an object");
  }
  const r = value as Record<string, unknown>;
  const session = r["session_id"];
  if (typeof session !== "string" || !SESSION_ID.test(session)) {
    return bad("session_id");
  }
  if (resuming !== undefined && session !== resuming) {
    return bad("a resume answered for another session");
  }
  const path = `${route}/${session}/signaling`;
  if (r["signaling_url"] !== path) {
    return bad("signaling_url");
  }
  const ticket = r["attach_ticket"];
  if (typeof ticket !== "string" || !ATTACH_TICKET.test(ticket)) {
    return bad("attach_ticket");
  }
  const grant = r["resume_grant"];
  if (grant !== undefined && (typeof grant !== "string" || !RESUME_GRANT.test(grant))) {
    return bad("resume_grant");
  }
  if (resuming !== undefined && grant === undefined) {
    return bad("a resume must rotate the resume grant");
  }
  const ice = r["ice_configuration"] as { iceServers?: unknown; iceTransportPolicy?: unknown } | undefined;
  if (typeof ice !== "object" || ice === null || !Array.isArray(ice.iceServers)) {
    return bad("ice_configuration");
  }
  const rtc: RTCConfiguration = { iceServers: ice.iceServers as RTCIceServer[] };
  if (ice.iceTransportPolicy === "relay" || ice.iceTransportPolicy === "all") {
    rtc.iceTransportPolicy = ice.iceTransportPolicy;
  }
  const maxDuration = r["max_duration_s"];
  const signaling = new URL(path, origin);
  signaling.protocol = origin.protocol === "https:" ? "wss:" : "ws:";
  return {
    sessionId: session,
    signalingUrl: signaling.toString(),
    attachTicket: ticket,
    rtc,
    maxDurationS: typeof maxDuration === "number" && maxDuration > 0 ? maxDuration : 0,
    resumeGrant: grant as string | undefined,
  };
}

export interface HostedWebRtcOptions extends Omit<WebRtcConnectOptions, "grant" | "iceServers">, HostedTarget {
  /** One-use session grant your backend minted (`sessions:mint`). */
  grant: string;
}

/**
 * Admits a session through the platform gateway and attaches over WebRTC, using the
 * platform's TURN relay. The connection's `hosted` holds what {@link resumeHostedWebRtc} needs.
 *
 * ```ts
 * const conn = await connectHostedWebRtc({
 *   gateway: "https://api.semafore.app", app: "my-agent", grant,
 *   optional: ["audio.input", "audio.output", "audio.opus"], microphone,
 * });
 * ```
 */
export async function connectHostedWebRtc(opts: HostedWebRtcOptions): Promise<WebRtcConnection> {
  const admission = await admitWebRtc(opts, { grant: opts.grant });
  return await attachAdmitted(opts, admission);
}

export interface ResumeOptions extends Omit<WebRtcConnectOptions, "grant" | "iceServers"> {
  fetch?: FetchLike;
  signal?: AbortSignal;
  /** How long to keep retrying while the old attachment detaches. Default 30 000 ms. */
  retryForMs?: number;
  /** Ask for missed events after attaching. Default true. */
  replay?: boolean;
}

/**
 * Resumes a hosted resident session after its transport was lost: closes what is left of the
 * old attachment, claims the resume grant (retrying while the runtime detaches the old
 * attachment), negotiates a new peer connection and asks for the events after
 * `previous.lastServerSeq`. They arrive on the returned connection, with their original
 * `server_seq`; a cursor the runtime no longer retains is answered with `replay_unavailable`
 * and a `runtime.snapshot`.
 *
 * Pass the same `required`/`optional` features and the microphone again. Throws
 * {@link AdmissionRefused} (check `stateLost`) when the session cannot be resumed.
 */
export async function resumeHostedWebRtc(previous: WebRtcConnection, opts: ResumeOptions = {}): Promise<WebRtcConnection> {
  const hosted = previous.hosted;
  if (hosted?.resumeGrant === undefined) {
    throw new ProtocolError("this session was not admitted with a resume grant");
  }
  previous.close();
  const target: HostedTarget = { gateway: hosted.gateway, app: hosted.app };
  if (opts.fetch !== undefined) target.fetch = opts.fetch;
  if (opts.signal !== undefined) target.signal = opts.signal;
  const until = Date.now() + (opts.retryForMs ?? RESUME_WINDOW_MS);
  let admission: Admission;
  for (;;) {
    try {
      admission = await admitWebRtc(target, { sessionId: hosted.sessionId, resumeGrant: hosted.resumeGrant });
      break;
    } catch (e) {
      // 409: the old attachment has not detached yet; the grant was not spent.
      if (!(e instanceof AdmissionRefused) || e.status !== 409 || Date.now() >= until) {
        throw e;
      }
      await new Promise((resolve) => setTimeout(resolve, RESUME_RETRY_MS));
    }
  }
  const conn = await attachAdmitted({ ...opts, gateway: hosted.gateway, app: hosted.app }, admission, previous);
  if (opts.replay ?? true) {
    conn.replay(previous.lastServerSeq);
  }
  return conn;
}

async function attachAdmitted(
  opts: Omit<WebRtcConnectOptions, "grant" | "iceServers"> & HostedTarget,
  admission: Admission,
  previous?: WebRtcConnection,
): Promise<WebRtcConnection> {
  const hosted: HostedSession = {
    gateway: gatewayOrigin(opts.gateway).origin,
    app: opts.app,
    sessionId: admission.sessionId,
    resumeGrant: admission.resumeGrant,
    maxDurationS: admission.maxDurationS,
  };
  const target = {
    url: admission.signalingUrl,
    protocols: [`sema-attach.${admission.attachTicket}`],
    rtc: admission.rtc,
    hosted,
    ...(previous !== undefined ? { previous } : {}),
  };
  return await attachWebRtc(target, opts);
}
