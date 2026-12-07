/** Serving an agent, and running conformance transcripts against the kernel. */
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { Agent } from "./agent.ts";
import { native } from "./native.ts";

const KEEP_ALIVE_MS = 1 << 30;

export interface ServeOptions {
  /** Default `SEMAFORE_HOST`, else 127.0.0.1. */
  host?: string;
  /** Default `PORT`, else 8765; 0 picks a free port. */
  port?: number;
  /** Reported to clients in `runtime.welcome`. */
  revision?: string;
}

/** A running server. */
export interface Served {
  readonly host: string;
  readonly port: number;
  /** The agent's WebSocket URL. */
  readonly url: string;
  /** Resolves when the server has stopped; rejects if it failed. */
  readonly done: Promise<void>;
  stop(): Promise<void>;
}

/**
 * Serves `agent` over WebSocket on `/agent`, and over WebRTC on `/signal` when the platform
 * assigns an ICE port (`SEMA_WEBRTC_ICE_UDP_PORT`). The port is bound when this returns.
 */
export function serve(agent: Agent, opts: ServeOptions = {}): Served {
  const binding = native();
  const spec = new binding.AgentSpec(
    agent.models.fast.native,
    agent.spec(opts.revision),
    agent.dispatch,
    agent.cancel,
  );
  const server = binding.Server.bind(opts.host, opts.port);
  // The kernel's calls into JavaScript never keep Node alive; this timer does, while serving.
  const keepAlive = setInterval(() => {}, KEEP_ALIVE_MS);
  const done = server.serve(spec).finally(() => clearInterval(keepAlive));
  const host = server.host.includes(":") ? `[${server.host}]` : server.host;
  return {
    host: server.host,
    port: server.port,
    url: `ws://${host}:${server.port}/agent`,
    done,
    stop: async () => {
      server.stop();
      await done;
    },
  };
}

/** Serves `agent` until SIGINT or SIGTERM. */
export async function run(agent: Agent, opts: ServeOptions = {}): Promise<void> {
  const served = serve(agent, opts);
  console.log(`${agent.name} listening on ${served.url}`);
  const stop = () => void served.stop();
  process.once("SIGINT", stop);
  process.once("SIGTERM", stop);
  try {
    await served.done;
  } finally {
    process.off("SIGINT", stop);
    process.off("SIGTERM", stop);
  }
}

/** The kernel's protocol version. */
export function protocolVersion(): string {
  return native().protocolVersion();
}

export interface TranscriptReport {
  name: string;
  ok: boolean;
  error: string | null;
  frames: unknown[];
}

/** Runs one conformance transcript (its JSON text) against the kernel. */
export function runTranscript(json: string): TranscriptReport {
  return JSON.parse(native().runTranscript(json)) as TranscriptReport;
}

/** Runs every `*.json` transcript in `directory`. */
export function runConformance(directory: string): TranscriptReport[] {
  return readdirSync(directory)
    .filter((f) => f.endsWith(".json"))
    .sort()
    .map((f) => runTranscript(readFileSync(join(directory, f), "utf8")));
}
