/**
 * Agents in TypeScript, with the same model as the Python SDK: tools the model may call,
 * handlers for context changes, and tasks whose results are fenced on what they read.
 *
 * Agent code runs on the Node event loop. The Rust kernel never waits on it to fence output
 * or to handle an interrupt, so a slow handler delays only other handlers.
 */
import type { Model } from "./models.ts";
import type { NativeSession } from "./native.ts";

export type Lane = "control" | "responsive" | "perception" | "background";
export type Survives = "turn" | "interrupt" | "detach";

/** JSON Schema for a tool's arguments (an object schema). */
export type JsonSchema = Record<string, unknown>;

/** A committed context change. */
export class Change {
  readonly key: string;
  readonly version: number;
  readonly contextVersion: number;
  readonly value: unknown;

  constructor(key: string, version: number, contextVersion: number, value: unknown) {
    this.key = key;
    this.version = version;
    this.contextVersion = contextVersion;
    this.value = value;
  }

  /**
   * For `obs.*` keys, the observation payload: text, the JSON value, or for a camera still
   * its description (`{kind: "image", codec, bytes}`; read the image with `ctx.image`).
   */
  get observation(): unknown {
    const data = isRecord(this.value) ? this.value["data"] : undefined;
    if (!isRecord(data)) {
      return undefined;
    }
    if (data["kind"] === "text") {
      return data["text"];
    }
    if (data["kind"] === "image") {
      return data;
    }
    return data["value"];
  }
}

/** A camera still from a `video.input` track. */
export interface Image {
  readonly trackId: string;
  readonly seq: number;
  /** On the client's clock for that track. */
  readonly capturedAtMs: number;
  readonly codec: string;
  /** The encoded image exactly as the client sent it. */
  readonly data: Uint8Array;
  readonly mediaType: string;
}

export interface SpawnOptions {
  /** Keys whose current versions the task's result depends on. */
  reads?: readonly string[];
  lane?: Lane;
  /** `turn` (default) is cancelled when the turn is interrupted; `interrupt` keeps running. */
  survives?: Survives;
  /** Seconds. */
  deadline?: number;
  /** Arguments passed to the task; must be JSON. */
  args?: Record<string, unknown>;
}

/** What handlers and tools see of their session. */
/** Native attribution, never an authorization grant or prompt content. */
export interface ProviderContext {
  readonly session_id: string;
  readonly generation?: number;
  readonly output_id?: string;
}

export class Context {
  readonly #agent: Agent;
  /** @internal */
  readonly session: NativeSession;
  /** Aborted when the runtime no longer needs this call (interrupt, session end). */
  readonly signal: AbortSignal;

  /** @internal */
  constructor(agent: Agent, session: NativeSession, signal: AbortSignal) {
    this.#agent = agent;
    this.session = session;
    this.signal = signal;
  }

  get sessionId(): string {
    return this.session.sessionId;
  }

  get requestContext(): ProviderContext {
    return JSON.parse(this.session.requestContext) as ProviderContext;
  }

  /** Explicit reliable event; requires app.events. Private context stays private. */
  publish(topic: string, data: unknown): void {
    this.session.publish(topic, toJson(data), undefined);
  }

  get models(): Models {
    return this.#agent.models;
  }

  /** The latest committed value of `key`, or `fallback`. */
  get<T = unknown>(key: string, fallback?: T): T | undefined {
    const raw = this.session.get(key);
    return raw === null ? fallback : (JSON.parse(raw) as T);
  }

  /** Every committed key and value. */
  snapshot(): Record<string, unknown> {
    return JSON.parse(this.session.snapshot()) as Record<string, unknown>;
  }

  /** The newest kept camera still of `trackId`. */
  image(trackId = "camera"): Image | undefined {
    const found = this.session.image(trackId);
    if (found === null) {
      return undefined;
    }
    return {
      trackId,
      seq: found.seq,
      capturedAtMs: found.capturedAtMs,
      codec: found.codec,
      data: new Uint8Array(found.data),
      mediaType: `image/${found.codec}`,
    };
  }

  /**
   * Writes `key` unconditionally: perception and agent state. The session applies it in
   * order with other events, so `get` sees it shortly after, not necessarily at once.
   */
  commit(key: string, value: unknown): void {
    this.session.commit(key, toJson(value));
  }

  /**
   * Starts `fn(ctx, args)` as a task. Its result is committed only if every key in `reads`
   * is unchanged when it finishes.
   */
  spawn(fn: TaskFn, opts: SpawnOptions = {}): void {
    const name = this.#agent.task(fn);
    const deadlineMs = opts.deadline === undefined ? undefined : Math.max(1, Math.trunc(opts.deadline * 1000));
    this.session.spawn(
      name,
      [...(opts.reads ?? [])],
      opts.lane ?? "background",
      opts.survives ?? "turn",
      deadlineMs,
      JSON.stringify(opts.args ?? {}),
    );
  }
}

/** Context inside a task. `commit` is fenced on the task's reads. */
export class TaskContext extends Context {
  readonly taskId: string;
  readonly deps: readonly unknown[];
  /** @internal */
  result: { key: string; value: unknown } | undefined;

  /** @internal */
  constructor(agent: Agent, session: NativeSession, signal: AbortSignal, taskId: string, deps: unknown[]) {
    super(agent, session, signal);
    this.taskId = taskId;
    this.deps = deps;
  }

  /** Fenced on this task's state, deadline, originating turn and reads at publication. */
  override publish(topic: string, data: unknown): void {
    this.session.publish(topic, toJson(data), this.taskId);
  }

  /** Commits `value` when the task finishes, if its reads are still current. One per task. */
  override commit(key: string, value: unknown): void {
    if (this.result !== undefined) {
      throw new Error("a task commits at most one result");
    }
    toJson(value); // reject values that cannot cross now, not when the task ends
    this.result = { key, value };
  }
}

export type ToolFn = (ctx: Context, args: Record<string, unknown>) => unknown;
export type Handler = (ctx: Context, change: Change) => Promise<void>;
export type TaskFn = (ctx: TaskContext, args: Record<string, unknown>) => Promise<void>;

export interface ToolOptions {
  description?: string;
  /** JSON Schema for the arguments. Default: no arguments. */
  parameters?: JsonSchema;
  /** Tools read. Effects in the world are durable actions, which this runtime does not have yet. */
  effect?: "read";
}

export interface Models {
  readonly fast: Model;
  readonly slow: Model;
  readonly extra: Readonly<Record<string, Model>>;
}

export interface AgentOptions {
  instructions?: string;
  /** For background tasks; defaults to `model`. */
  slow?: Model;
  models?: Record<string, Model>;
}

interface Tool {
  readonly name: string;
  readonly description: string;
  readonly parameters: JsonSchema;
  readonly fn: ToolFn;
}

const EMPTY_PARAMETERS: JsonSchema = { type: "object", properties: {}, additionalProperties: false };
/** Cancels that arrive before their call are kept briefly; beyond this many the oldest go. */
const EARLY_CANCEL_LIMIT = 1024;

/** A realtime agent. Register tools, handlers and tasks before serving it. */
export class Agent {
  readonly name: string;
  readonly instructions: string;
  readonly models: Models;
  readonly #tools = new Map<string, Tool>();
  readonly #handlers: { pattern: string; fn: Handler }[] = [];
  readonly #tasks = new Map<string, TaskFn>();
  readonly #taskNames = new WeakMap<TaskFn, string>();
  readonly #pending = new Map<number, AbortController>();
  readonly #earlyCancels = new Set<number>();

  constructor(name: string, model: Model, opts: AgentOptions = {}) {
    this.name = name;
    this.instructions = opts.instructions ?? "";
    this.models = Object.freeze({ fast: model, slow: opts.slow ?? model, extra: Object.freeze({ ...opts.models }) });
  }

  /** Registers a tool the model may call with `(ctx, args)`. */
  tool(name: string, opts: ToolOptions, fn: ToolFn): this {
    if (opts.effect !== undefined && opts.effect !== "read") {
      throw new TypeError("tools with effects are durable actions, which the TypeScript runtime does not have yet");
    }
    if (this.#tools.has(name)) {
      throw new Error(`tool ${JSON.stringify(name)} is already registered`);
    }
    const parameters = opts.parameters ?? EMPTY_PARAMETERS;
    if (parameters["type"] !== "object") {
      throw new TypeError("tool parameters must be an object schema");
    }
    this.#tools.set(name, { name, description: opts.description ?? "", parameters, fn });
    return this;
  }

  /** Calls `fn` whenever a matching key changes: a key, a prefix ending in `*`, or `*`. */
  on(pattern: string, fn: Handler): this {
    this.#handlers.push({ pattern, fn });
    return this;
  }

  /**
   * Registers `fn` as a task and returns its name; `ctx.spawn` does this for you. The name
   * defaults to the function's name and must be stable across restarts for tasks that
   * survive a reattach, so two different functions cannot share one.
   */
  task(fn: TaskFn, name?: string): string {
    const known = this.#taskNames.get(fn);
    if (known !== undefined) {
      if (name !== undefined && name !== known) {
        throw new Error(`this task is already registered as ${JSON.stringify(known)}`);
      }
      return known;
    }
    const chosen = name ?? fn.name;
    if (chosen === "") {
      throw new Error("anonymous tasks need a name: agent.task(fn, name)");
    }
    if (this.#tasks.has(chosen)) {
      throw new Error(`another task is already registered as ${JSON.stringify(chosen)}`);
    }
    this.#tasks.set(chosen, fn);
    this.#taskNames.set(fn, chosen);
    return chosen;
  }

  /** @internal What the kernel needs to build the agent. */
  spec(revision?: string): { systemPrompt: string; toolsJson: string; watched: string[]; revision?: string } {
    const tools = [...this.#tools.values()].map((t) => ({
      name: t.name,
      description: t.description,
      parameters: t.parameters,
    }));
    const watched = [...new Set(this.#handlers.map((h) => h.pattern))].sort();
    return {
      systemPrompt: this.instructions,
      toolsJson: JSON.stringify(tools),
      watched,
      ...(revision === undefined ? {} : { revision }),
    };
  }

  /** @internal Called by the kernel for every agent call. */
  readonly dispatch = async (
    id: number,
    method: string,
    argsJson: string,
    session: NativeSession | null,
  ): Promise<string | null> => {
    const abort = new AbortController();
    if (this.#earlyCancels.delete(id)) {
      abort.abort();
    }
    this.#pending.set(id, abort);
    try {
      if (session === null) {
        throw new Error(`${method} needs a session`);
      }
      const args = JSON.parse(argsJson) as Record<string, unknown>;
      return await this.#run(method, args, session, abort.signal);
    } finally {
      this.#pending.delete(id);
    }
  };

  /** @internal Called by the kernel when it drops a pending call. */
  readonly cancel = (id: number): void => {
    const pending = this.#pending.get(id);
    if (pending !== undefined) {
      pending.abort();
      return;
    }
    // The cancel overtook its call; remember it so the call starts aborted.
    this.#earlyCancels.add(id);
    if (this.#earlyCancels.size > EARLY_CANCEL_LIMIT) {
      const oldest = this.#earlyCancels.values().next().value;
      if (oldest !== undefined) {
        this.#earlyCancels.delete(oldest);
      }
    }
  };

  async #run(method: string, args: Record<string, unknown>, session: NativeSession, signal: AbortSignal) {
    switch (method) {
      case "callTool":
        return this.#callTool(String(args["name"]), args["arguments"], new Context(this, session, signal));
      case "onChange":
        await this.#onChange(args, new Context(this, session, signal));
        return null;
      case "runTask":
        return this.#runTask(args, session, signal);
      default:
        throw new Error(`unknown agent call ${JSON.stringify(method)}`);
    }
  }

  async #callTool(name: string, rawArgs: unknown, ctx: Context): Promise<string> {
    const tool = this.#tools.get(name);
    if (tool === undefined) {
      throw new Error(`unknown tool ${JSON.stringify(name)}`);
    }
    // Models send arguments as JSON text.
    const args = typeof rawArgs === "string" ? (rawArgs.trim() === "" ? {} : JSON.parse(rawArgs)) : (rawArgs ?? {});
    if (!isRecord(args)) {
      throw new TypeError("tool arguments must be a JSON object");
    }
    try {
      return toJson(await tool.fn(ctx, args));
    } catch (e) {
      console.error(`semafore: tool ${name} failed:`, e);
      throw e;
    }
  }

  async #onChange(args: Record<string, unknown>, ctx: Context): Promise<void> {
    const key = String(args["key"]);
    const change = new Change(key, Number(args["version"]), Number(args["context_version"]), args["value"]);
    for (const { pattern, fn } of this.#handlers) {
      if (!matches(pattern, key)) {
        continue;
      }
      try {
        await fn(ctx, change);
      } catch (e) {
        console.error(`semafore: handler for ${pattern} failed on ${key}:`, e);
      }
    }
  }

  async #runTask(args: Record<string, unknown>, session: NativeSession, signal: AbortSignal): Promise<string> {
    const name = String(args["name"]);
    const fn = this.#tasks.get(name);
    if (fn === undefined) {
      return JSON.stringify({ kind: "failed", reason: `unknown task ${JSON.stringify(name)}` });
    }
    const deps = Array.isArray(args["deps"]) ? (args["deps"] as unknown[]) : [];
    const ctx = new TaskContext(this, session, signal, String(args["task_id"]), deps);
    const taskArgs = isRecord(args["args"]) ? args["args"] : {};
    try {
      await fn(ctx, taskArgs);
    } catch (e) {
      console.error(`semafore: task ${name} (${ctx.taskId}) failed:`, e);
      const reason = e instanceof Error ? `${e.name}: ${e.message}` : String(e);
      return JSON.stringify({ kind: "failed", reason });
    }
    if (ctx.result === undefined) {
      return JSON.stringify({ kind: "done" });
    }
    return JSON.stringify({ kind: "commit", key: ctx.result.key, value: ctx.result.value });
  }
}

function matches(pattern: string, key: string): boolean {
  return pattern.endsWith("*") ? key.startsWith(pattern.slice(0, -1)) : pattern === key;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

/** JSON for a value crossing to the kernel; `undefined` becomes `null`. */
function toJson(value: unknown): string {
  const s = JSON.stringify(value === undefined ? null : value);
  if (s === undefined) {
    throw new TypeError("value is not representable as JSON");
  }
  return s;
}
