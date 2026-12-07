/** Chat models the kernel runs. Provider keys are read inside Rust and never enter JavaScript. */
import { type NativeModel, native } from "./native.ts";

/** A streaming chat model implemented in the kernel. */
export class Model {
  /** @internal */
  readonly native: NativeModel;

  /** @internal Use the factories below. */
  constructor(model: NativeModel) {
    this.native = model;
  }

  get name(): string {
    return this.native.name;
  }
}

/** One step of a scripted reply. `{tool}` in text is replaced by the latest tool result. */
export type FakeStep =
  | { kind: "text"; text: string; delay_ms?: number }
  | { kind: "tool_call"; name: string; arguments: unknown }
  | { kind: "echo"; delay_ms?: number }
  | { kind: "images" };

export interface OpenAiCompatibleOptions {
  /** Default `https://api.openai.com/v1`. */
  baseUrl?: string;
  /** Environment variable holding the key; `null` for endpoints without one. Default `OPENAI_API_KEY`. */
  apiKeyEnv?: string | null;
  /** Show the newest still of each camera track on every user turn. */
  vision?: boolean;
}

/** An OpenAI-compatible endpoint: OpenAI, vLLM, or vLLM served on Semafore. */
export function openaiCompatible(model: string, opts: OpenAiCompatibleOptions = {}): Model {
  const keyEnv = opts.apiKeyEnv === undefined ? "OPENAI_API_KEY" : (opts.apiKeyEnv ?? undefined);
  return new Model(
    native().Model.openaiCompatible(model, opts.baseUrl ?? "https://api.openai.com/v1", keyEnv, opts.vision ?? false),
  );
}

/** A scripted model for tests and offline work: one script per reply, the last repeats. */
export function fake(scripts?: readonly (readonly FakeStep[])[], opts: { vision?: boolean } = {}): Model {
  const json = scripts === undefined ? undefined : JSON.stringify(scripts);
  return new Model(native().Model.fake(json, opts.vision ?? false));
}

/** Echoes the user word by word, `delayMs` apart. */
export function echo(delayMs = 0): Model {
  return fake([[{ kind: "echo", delay_ms: delayMs }]]);
}
