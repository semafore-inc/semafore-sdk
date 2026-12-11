/**
 * `@semafore-inc/runtime`: realtime agents in TypeScript on the Semafore Rust kernel.
 *
 * ```ts
 * import { Agent, models, run } from "@semafore-inc/runtime";
 *
 * const agent = new Agent("cook", models.openaiCompatible("gpt-4o-mini"), { instructions: "Be brief." });
 * agent.tool("lookup_recipe", {
 *   description: "Find a recipe.",
 *   parameters: { type: "object", properties: { dish: { type: "string" } }, required: ["dish"] },
 * }, async (_ctx, { dish }) => ({ dish }));
 * await run(agent);
 * ```
 */
export {
  Agent,
  type AgentOptions,
  Change,
  Context,
  type Handler,
  type Image,
  type JsonSchema,
  type Lane,
  type Models,
  type ProviderContext,
  type SpawnOptions,
  type Survives,
  TaskContext,
  type TaskFn,
  type ToolFn,
  type ToolOptions,
} from "./agent.ts";
export * as models from "./models.ts";
export { type FakeStep, Model, type OpenAiCompatibleOptions } from "./models.ts";
export { bindingPath, type BindingSources, resolveBinding } from "./native.ts";
export { type Host, PLATFORMS, type Platform, packageName, platformFor } from "./platform.ts";
export {
  protocolVersion,
  run,
  runConformance,
  runTranscript,
  type ServeOptions,
  type Served,
  serve,
  type TranscriptReport,
} from "./serve.ts";
