/** Fake WebSocket, RTCPeerConnection and data channel for the WebRTC client tests. */

import type { PeerConnectionLike, WebSocketLike } from "../src/index.ts";

export const WELCOME = {
  v: 1,
  type: "runtime.welcome",
  session_id: "ses_1",
  attachment_epoch: 1,
  payload: {
    version: 1,
    features: ["text.control", "audio.input", "audio.output", "audio.opus"],
    limits: {},
    command_window: { id: "w1" },
  },
};

/** What the fake runtime does when the offer arrives. */
export type Script = { answer: "ok" | "error" | "garbage"; welcome: "ok" | "refuse"; open: boolean; epoch?: number };

export class FakeChannel {
  readyState: RTCDataChannelState = "connecting";
  binaryType = "blob";
  sent: Array<string | Uint8Array> = [];
  onopen: (() => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;
  onmessage: ((ev: { data: unknown }) => void) | null = null;
  readonly label: string;
  private readonly script: Script;
  constructor(label: string, script: Script) {
    this.label = label;
    this.script = script;
  }
  send(data: string | Uint8Array) {
    this.sent.push(data);
    const frame = typeof data === "string" ? (JSON.parse(data) as { type: string }) : undefined;
    if (frame?.type === "runtime.hello") {
      const reply =
        this.script.welcome === "ok"
          ? { ...WELCOME, attachment_epoch: this.script.epoch ?? 1 }
          : { v: 1, type: "runtime.error", payload: { code: "unsupported_feature", message: "no" } };
      queueMicrotask(() => this.onmessage?.({ data: JSON.stringify(reply) }));
    }
  }
  close() {
    this.readyState = "closed";
    this.onclose?.();
  }
}

export function fakes(script: Script) {
  const made: { ws?: FakeSocket; pc?: FakePeer } = {};
  class FakeSocket {
    readyState = 0;
    sent: string[] = [];
    url: string;
    protocols: string[];
    onopen: (() => void) | null = null;
    onerror: (() => void) | null = null;
    onclose: ((ev: { code: number; reason: string }) => void) | null = null;
    onmessage: ((ev: { data: unknown }) => void) | null = null;
    constructor(url: string, protocols: string[] = []) {
      this.url = url;
      this.protocols = protocols;
      made.ws = this;
      setTimeout(() => {
        this.readyState = 1;
        this.onopen?.();
      }, 0);
    }
    send(data: string) {
      this.sent.push(data);
      const msg = JSON.parse(data) as { type: string };
      if (msg.type !== "offer") return;
      const reply =
        script.answer === "ok"
          ? JSON.stringify({ type: "answer", sdp: "v=0 answer" })
          : script.answer === "error"
            ? JSON.stringify({ type: "error", message: "no webrtc here" })
            : "not json";
      setTimeout(() => this.onmessage?.({ data: reply }), 0);
    }
    close(code = 1000) {
      this.readyState = 3;
      this.onclose?.({ code, reason: "" });
    }
  }
  class FakePeer {
    iceGatheringState = "complete";
    connectionState = "new";
    localDescription: { sdp: string } | null = null;
    remote: unknown;
    transceivers: Array<{ what: unknown; direction: string }> = [];
    channel?: FakeChannel;
    closed = false;
    ontrack: unknown = null;
    onconnectionstatechange: (() => void) | null = null;
    onicegatheringstatechange: (() => void) | null = null;
    config: unknown;
    constructor(config?: unknown) {
      this.config = config;
      made.pc = this;
    }
    createDataChannel(label: string) {
      this.channel = new FakeChannel(label, script);
      return this.channel;
    }
    addTransceiver(what: unknown, init: { direction: string }) {
      this.transceivers.push({ what, direction: init.direction });
    }
    async createOffer() {
      return { type: "offer", sdp: "v=0 offer" };
    }
    async setLocalDescription(d: { sdp: string }) {
      this.localDescription = d;
    }
    async setRemoteDescription(d: unknown) {
      this.remote = d;
      if (script.open) {
        setTimeout(() => {
          this.channel!.readyState = "open";
          this.channel!.onopen?.();
        }, 0);
      }
    }
    close() {
      this.closed = true;
    }
  }
  return {
    made,
    WebSocket: FakeSocket as unknown as WebSocketLike,
    RTCPeerConnection: FakePeer as unknown as PeerConnectionLike,
  };
}

// Node has MediaStream only in browsers; the client needs it for RTP audio.
class FakeMediaStream {
  tracks: unknown[] = [];
  addTrack(t: unknown) {
    this.tracks.push(t);
  }
}
(globalThis as { MediaStream?: unknown }).MediaStream ??= FakeMediaStream;

