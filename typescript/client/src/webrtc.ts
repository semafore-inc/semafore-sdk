/**
 * WebRTC attachment (runtime feature `webrtc`): the runtime protocol on the `control` data
 * channel, microphone and spoken replies as Opus RTP.
 *
 * The contract, served on the agent's `/signal` WebSocket:
 * - The client sends `{"type":"offer","sdp":...}`; the runtime answers
 *   `{"type":"answer","sdp":...}` or `{"type":"error","message":...}` and closes.
 * - The attachment lasts as long as the signaling socket. Closing it ends the transport (a
 *   resident session parks for reattach, as on WebSocket).
 * - The runtime is ICE lite with one advertised candidate, so no trickle candidates are sent.
 * - With an audio section, the microphone goes out as Opus RTP into the client's open Opus
 *   audio track, and spoken replies come back as Opus RTP (a `MediaStream` to play) instead
 *   of binary frames. RTP playback has no per-chunk clock here, so do not request
 *   `playback.ack` with RTP audio: an interrupted reply would keep nothing as heard.
 */

import {
  AgentConnection,
  type AudioTrack,
  type ConnectOptions,
  negotiate,
  type Transport,
  type WebSocketLike,
} from "./connection.ts";
import { Feature, ProtocolError, type Welcome } from "./protocol.ts";

/** Label of the data channel that carries the runtime protocol. */
export const CONTROL_CHANNEL = "control";
/** Path of the signaling WebSocket on the agent. */
export const SIGNAL_PATH = "/signal";
/** Longest wait for local ICE candidates before the offer is sent anyway. */
const GATHER_LIMIT_MS = 1_000;
/** Sample rate of WebRTC Opus (RTP clock). */
const RTP_OPUS_RATE = 48_000;

/** The parts of `RTCPeerConnection` this client uses. */
export type PeerConnectionLike = new (config?: RTCConfiguration) => RTCPeerConnection;

export interface WebRtcConnectOptions extends Omit<ConnectOptions, "WebSocket"> {
  /**
   * Microphone track to send as Opus RTP. When set and the session negotiated `audio.input`
   * and `audio.opus`, an Opus track named `mic` is opened for it after the welcome.
   */
  microphone?: MediaStreamTrack;
  /** Receive spoken replies as RTP audio. Default: when `audio.output` is requested. */
  receiveAudio?: boolean;
  /** STUN/TURN servers (a relay is needed when UDP to the agent is blocked). */
  iceServers?: RTCIceServer[];
  WebSocket?: WebSocketLike;
  RTCPeerConnection?: PeerConnectionLike;
}

/** A platform-hosted WebRTC session: what resuming it needs (ADR-078). */
export interface HostedSession {
  /** Gateway origin, for example `https://api.semafore.app`. */
  readonly gateway: string;
  readonly app: string;
  /** The platform's session ID (32 hex), stable across resumes. */
  readonly sessionId: string;
  /** One-use credential for the next resume; rotated by each successful resume. */
  readonly resumeGrant: string | undefined;
  readonly maxDurationS: number;
}

/** A session attached over WebRTC. Close it with {@link AgentConnection.close}. */
export class WebRtcConnection extends AgentConnection {
  readonly peer: RTCPeerConnection;
  /** Spoken replies as RTP audio: play it in an `<audio>` element. */
  readonly remoteAudio: MediaStream | undefined;
  /** The Opus track the microphone RTP feeds, once opened. */
  readonly microphoneTrack: AudioTrack | undefined;
  /** Set when the session was admitted through the platform gateway. */
  readonly hosted: HostedSession | undefined;

  /** Use {@link connectAgentWebRtc} or `connectHostedWebRtc`. */
  constructor(
    transport: Transport,
    welcome: Welcome,
    peer: RTCPeerConnection,
    remoteAudio: MediaStream | undefined,
    microphone: boolean,
    hosted?: HostedSession,
    previous?: WebRtcConnection,
  ) {
    super(transport, welcome, previous);
    this.peer = peer;
    this.remoteAudio = remoteAudio;
    this.hosted = hosted;
    const canMic = this.has(Feature.audioInput) && this.has(Feature.audioOpus);
    if (microphone && canMic) {
      // The runtime kept the old mic track, but RTP on this new peer restarts its numbering:
      // reopen the track so the runtime maps this peer's packets to it from the start.
      if (previous?.microphoneTrack !== undefined) {
        this._command("track.close", { track_id: previous.microphoneTrack.trackId });
      }
      this.microphoneTrack = this.openAudio("mic", { codec: "opus", sampleRate: RTP_OPUS_RATE, channels: 1 });
    } else {
      this.microphoneTrack = undefined;
    }
  }
}

/** Where and how to signal, and the ICE configuration to use. */
export interface AttachTarget {
  /** Absolute `ws:` or `wss:` signaling URL. */
  url: string;
  /** WebSocket subprotocols carrying the platform credential, if any. */
  protocols: string[];
  rtc: RTCConfiguration;
  hosted?: HostedSession;
  previous?: WebRtcConnection;
}

/** The signaling URL for an agent URL: same origin, path `/signal`. */
export function signalUrl(agentUrl: string): string {
  const u = new URL(agentUrl);
  if (u.protocol !== "ws:" && u.protocol !== "wss:") {
    throw new ProtocolError("url must start with ws:// or wss://");
  }
  u.pathname = SIGNAL_PATH;
  return u.toString();
}

/**
 * Attaches over WebRTC: signals on the agent's `/signal`, opens the `control` data channel
 * and negotiates the session on it.
 *
 * ```ts
 * const mic = (await navigator.mediaDevices.getUserMedia({ audio: true })).getAudioTracks()[0];
 * const conn = await connectAgentWebRtc("ws://127.0.0.1:8765/agent", {
 *   optional: ["audio.input", "audio.output", "audio.opus"],
 *   microphone: mic,
 * });
 * audioElement.srcObject = conn.remoteAudio;
 * ```
 */
export async function connectAgentWebRtc(url: string, opts: WebRtcConnectOptions = {}): Promise<WebRtcConnection> {
  return await attachWebRtc(
    {
      url: signalUrl(url),
      protocols: opts.grant ? [`sema-grant.${opts.grant}`] : [],
      rtc: { iceServers: opts.iceServers ?? [] },
    },
    opts,
  );
}

/**
 * The WebRTC handshake shared by direct and platform attachments: one non-trickle offer on
 * the signaling socket, the `control` data channel, then `runtime.hello` on it. On any
 * failure the peer and the signaling socket are closed.
 */
export async function attachWebRtc(target: AttachTarget, opts: WebRtcConnectOptions = {}): Promise<WebRtcConnection> {
  const WS = opts.WebSocket ?? (globalThis as { WebSocket?: WebSocketLike }).WebSocket;
  const PC = opts.RTCPeerConnection ?? (globalThis as { RTCPeerConnection?: PeerConnectionLike }).RTCPeerConnection;
  if (WS === undefined || PC === undefined) {
    throw new ProtocolError("WebRTC needs WebSocket and RTCPeerConnection");
  }
  const timeoutMs = opts.timeoutMs ?? 10_000;
  const deadline = Date.now() + timeoutMs;
  const left = (): number => Math.max(0, deadline - Date.now());
  const wantsAudio = opts.receiveAudio ?? (opts.optional ?? []).includes(Feature.audioOutput);

  const signal = new WS(target.url, target.protocols);
  const peer = new PC(target.rtc);
  const shutdown = (): void => {
    peer.close();
    if (signal.readyState <= 1) {
      signal.close(1000);
    }
  };
  try {
    const channel = peer.createDataChannel(CONTROL_CHANNEL, { ordered: true });
    channel.binaryType = "arraybuffer";
    if (opts.microphone !== undefined) {
      peer.addTransceiver(opts.microphone, { direction: wantsAudio ? "sendrecv" : "sendonly" });
    } else if (wantsAudio) {
      peer.addTransceiver("audio", { direction: "recvonly" });
    }
    let remoteAudio: MediaStream | undefined;
    if (opts.microphone !== undefined || wantsAudio) {
      remoteAudio = new MediaStream();
      const sink = remoteAudio;
      peer.ontrack = (ev: RTCTrackEvent) => {
        if (ev.track.kind === "audio") {
          sink.addTrack(ev.track);
        }
      };
    }

    await opened(signal, left());
    await peer.setLocalDescription(await peer.createOffer());
    await gathered(peer, Math.min(GATHER_LIMIT_MS, left()));
    const offer = peer.localDescription?.sdp;
    if (offer === undefined) {
      throw new ProtocolError("no local offer");
    }
    signal.send(JSON.stringify({ type: "offer", sdp: offer }));
    const answer = await answered(signal, left());
    await peer.setRemoteDescription({ type: "answer", sdp: answer });
    await channelOpen(channel, peer, left());

    const transport = dataChannelTransport(channel, peer, signal);
    const welcome = await negotiate(transport, opts, left());
    return new WebRtcConnection(
      transport,
      welcome,
      peer,
      remoteAudio,
      opts.microphone !== undefined,
      target.hosted,
      target.previous,
    );
  } catch (e) {
    shutdown();
    throw e;
  }
}

/**
 * Adapts the `control` data channel to a {@link Transport}. The attachment ends when the
 * channel, the peer connection or the signaling socket closes; closing it closes all three.
 */
export function dataChannelTransport(
  channel: RTCDataChannel,
  peer: RTCPeerConnection,
  signal: WebSocket,
): Transport {
  let ended = false;
  const t: Transport = {
    send: (data) => (typeof data === "string" ? channel.send(data) : channel.send(data as Uint8Array<ArrayBuffer>)),
    get open() {
      return !ended && channel.readyState === "open";
    },
    close: (code = 1000) => {
      end("closed by the client");
      channel.close();
      peer.close();
      if (signal.readyState <= 1) {
        signal.close(code);
      }
    },
    onmessage: undefined,
    onclose: undefined,
  };
  const end = (reason: string): void => {
    if (!ended) {
      ended = true;
      t.onclose?.(reason);
    }
  };
  channel.onmessage = (ev: MessageEvent) => t.onmessage?.(ev.data);
  channel.onclose = () => end("control channel closed");
  channel.onerror = () => end("control channel error");
  signal.onclose = (ev: CloseEvent) => end(ev.reason || `signaling closed (${ev.code})`);
  signal.onmessage = null;
  peer.onconnectionstatechange = () => {
    if (peer.connectionState === "failed" || peer.connectionState === "closed") {
      end(`peer connection ${peer.connectionState}`);
    }
  };
  return t;
}

function withTimeout<T>(ms: number, what: string, run: (resolve: (v: T) => void, reject: (e: Error) => void) => void): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`timed out waiting for ${what}`)), ms);
    run(
      (v) => {
        clearTimeout(timer);
        resolve(v);
      },
      (e) => {
        clearTimeout(timer);
        reject(e);
      },
    );
  });
}

function opened(ws: WebSocket, ms: number): Promise<void> {
  return withTimeout(ms, "the signaling socket", (resolve, reject) => {
    ws.onopen = () => resolve();
    ws.onerror = () => reject(new Error("could not connect to the agent's signaling socket"));
    ws.onclose = (ev: CloseEvent) => reject(new Error(`signaling closed (${ev.code})`));
  });
}

function gathered(peer: RTCPeerConnection, ms: number): Promise<void> {
  if (peer.iceGatheringState === "complete") {
    return Promise.resolve();
  }
  // Send whatever was gathered when the limit passes: the runtime learns the client's
  // address from its connectivity checks anyway (ICE lite, peer-reflexive candidates).
  return new Promise<void>((resolve) => {
    const timer = setTimeout(resolve, ms);
    peer.onicegatheringstatechange = () => {
      if (peer.iceGatheringState === "complete") {
        clearTimeout(timer);
        resolve();
      }
    };
  });
}

function answered(ws: WebSocket, ms: number): Promise<string> {
  return withTimeout(ms, "the WebRTC answer", (resolve, reject) => {
    ws.onclose = (ev: CloseEvent) => reject(new Error(`signaling closed before the answer (${ev.code})`));
    ws.onmessage = (ev: MessageEvent) => {
      let msg: ReturnType<typeof parseSignal>;
      try {
        msg = parseSignal(ev.data);
      } catch (e) {
        reject(e as Error);
        return;
      }
      if (msg.type === "answer" && typeof msg.sdp === "string") {
        resolve(msg.sdp);
      } else if (msg.type === "error") {
        reject(new ProtocolError(`the agent refused WebRTC: ${String(msg.message ?? "no reason")}`));
      } else {
        reject(new ProtocolError(`unexpected signaling message ${String(msg.type)}`));
      }
    };
  });
}

function channelOpen(channel: RTCDataChannel, peer: RTCPeerConnection, ms: number): Promise<void> {
  if (channel.readyState === "open") {
    return Promise.resolve();
  }
  return withTimeout(ms, "the control channel (ICE, DTLS, SCTP)", (resolve, reject) => {
    channel.onopen = () => resolve();
    channel.onclose = () => reject(new Error("the control channel closed before opening"));
    peer.onconnectionstatechange = () => {
      if (peer.connectionState === "failed") {
        reject(new Error("the WebRTC connection failed (UDP to the agent blocked? try a TURN relay)"));
      }
    };
  });
}

/** Parses one signaling message; anything that is not a JSON object is a protocol error. */
export function parseSignal(data: unknown): { type?: unknown; sdp?: unknown; message?: unknown } {
  let value: unknown;
  try {
    value = JSON.parse(String(data));
  } catch {
    throw new ProtocolError("signaling message is not JSON");
  }
  if (typeof value !== "object" || value === null) {
    throw new ProtocolError("signaling message is not an object");
  }
  return value as { type?: unknown; sdp?: unknown; message?: unknown };
}
