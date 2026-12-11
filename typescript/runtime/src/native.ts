/**
 * The Rust kernel's Node binding (`crates/semafore-node`): a prebuilt per-platform package,
 * or a source build (`npm run build:native`).
 */
import { existsSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { currentHost, type Host, packageName, platformFor } from "./platform.ts";

/** A live session as the kernel exposes it; values cross as JSON strings. */
export interface NativeSession {
  readonly sessionId: string;
  readonly requestContext: string;
  publish(topic: string, dataJson: string, taskId: string | undefined): void;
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

/** Where to load the kernel from, in order. */
export interface BindingSources {
  /** `SEMAFORE_NODE_BINDING`, when set. */
  readonly override: string | undefined;
  /** A source build installed beside the package (`npm run build:native`). */
  readonly local: string;
  /** Resolves a module path, as `require.resolve` does; throws when absent. */
  readonly resolve: (specifier: string) => string;
  readonly exists: (path: string) => boolean;
  readonly host: Host;
}

/**
 * The binding to load: `SEMAFORE_NODE_BINDING`, else a source build beside the package,
 * else the prebuilt `@semafore-inc/runtime-<platform>` package npm installed for this machine.
 */
export function resolveBinding(src: BindingSources): string {
  if (src.override !== undefined && src.override !== "") {
    if (!src.exists(src.override)) {
      throw new Error(`SEMAFORE_NODE_BINDING points at ${src.override}, which does not exist`);
    }
    return src.override;
  }
  if (src.exists(src.local)) {
    return src.local;
  }
  const name = packageName(platformFor(src.host));
  try {
    return src.resolve(`${name}/semafore.node`);
  } catch {
    throw new Error(
      `the Semafore kernel for this machine (${name}) is not installed. Reinstall @semafore-inc/runtime ` +
        "without --no-optional / --omit=optional, or build from source with npm run build:native.",
    );
  }
}

/** Where the binding is loaded from on this machine. */
export function bindingPath(): string {
  const require = createRequire(import.meta.url);
  return resolveBinding({
    override: process.env["SEMAFORE_NODE_BINDING"],
    // src/native.ts and dist/native.js both sit one level below the package root.
    local: join(dirname(fileURLToPath(import.meta.url)), "..", "semafore.node"),
    resolve: (specifier) => require.resolve(specifier),
    exists: existsSync,
    host: currentHost(),
  });
}

/** Loads the binding once. */
export function native(): NativeBinding {
  if (loaded === undefined) {
    loaded = createRequire(import.meta.url)(bindingPath()) as NativeBinding;
  }
  return loaded;
}
