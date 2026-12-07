/**
 * The Rust kernel's Node binding (`crates/semafore-node`), loaded from `semafore.node`
 * beside the package. Build it with `npm run build:native`.
 */
import { existsSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

/** A live session as the kernel exposes it; values cross as JSON strings. */
export interface NativeSession {
  readonly sessionId: string;
  spawn(
    name: string,
    reads: string[],
    lane: string,
    survives: string,
    deadlineMs: number | undefined,
    argsJson: string | undefined,
  ): void;
  commit(key: string, valueJson: string): void;
  get(key: string): string | null;
  snapshot(): string;
  image(trackId: string): NativeImage | null;
}

export interface NativeImage {
  seq: number;
  capturedAtMs: number;
  codec: string;
  data: Buffer;
}

export interface NativeModel {
  readonly name: string;
}

export type Dispatch = (
  id: number,
  method: string,
  argsJson: string,
  session: NativeSession | null,
) => Promise<string | null>;

export interface NativeAgentOptions {
  systemPrompt: string;
  toolsJson: string;
  watched: string[];
  revision?: string | undefined;
}

export interface NativeServer {
  readonly host: string;
  readonly port: number;
  serve(spec: unknown): Promise<void>;
  stop(): void;
}

export interface NativeBinding {
  protocolVersion(): string;
  runTranscript(json: string): string;
  Model: {
    openaiCompatible(
      model: string,
      baseUrl: string,
      apiKeyEnv: string | undefined,
      vision: boolean | undefined,
    ): NativeModel;
    fake(scriptsJson: string | undefined, vision: boolean | undefined): NativeModel;
  };
  AgentSpec: new (
    model: NativeModel,
    options: NativeAgentOptions,
    dispatch: Dispatch,
    cancel: (id: number) => void,
  ) => unknown;
  Server: { bind(host: string | undefined, port: number | undefined): NativeServer };
}

let loaded: NativeBinding | undefined;

/** Where the binding is looked for: `SEMAFORE_NODE_BINDING`, else beside the package. */
export function bindingPath(): string {
  const override = process.env["SEMAFORE_NODE_BINDING"];
  if (override !== undefined && override !== "") {
    return override;
  }
  // src/native.ts and dist/native.js both sit one level below the package root.
  return join(dirname(fileURLToPath(import.meta.url)), "..", "semafore.node");
}

/** Loads the binding once. */
export function native(): NativeBinding {
  if (loaded === undefined) {
    const path = bindingPath();
    if (!existsSync(path)) {
      throw new Error(`the Semafore kernel is not built: ${path} is missing (run npm run build:native)`);
    }
    loaded = createRequire(import.meta.url)(path) as NativeBinding;
  }
  return loaded;
}
