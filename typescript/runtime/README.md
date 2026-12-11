# @semafore-inc/runtime

Realtime agents in TypeScript on the Semafore Rust kernel (Plan 30 S4). The kernel, the
same one the Python SDK uses, owns the session: turn taking, interrupts, the output fence,
context versions and task scheduling. Your code supplies tools, change handlers and tasks.
It runs on the Node event loop, and the kernel never waits on it to handle an interrupt.

```ts
import { Agent, models, run, type TaskContext } from "@semafore-inc/runtime";

const agent = new Agent("cook", models.openaiCompatible("gpt-4o-mini"), {
  instructions: "You help in the kitchen. Be brief.",
});

agent.tool(
  "lookup_recipe",
  {
    description: "Find a recipe.",
    parameters: {
      type: "object",
      properties: { dish: { type: "string" }, servings: { type: "integer" } },
      required: ["dish"],
    },
  },
  async (_ctx, { dish, servings }) => ({ dish, servings: servings ?? 1 }),
);

async function identify(ctx: TaskContext, { object }: Record<string, unknown>) {
  // ...slow work; ctx.signal aborts if the runtime no longer needs it
  ctx.commit("scene.identified", `a ${String(object)}`); // kept only if obs.camera is unchanged
}

agent.on("obs.camera", async (ctx, change) => {
  ctx.spawn(identify, { reads: [change.key], survives: "interrupt", args: { object: change.observation } });
});

await run(agent); // ws://127.0.0.1:8765/agent; PORT and SEMAFORE_HOST override
```

Clients connect with `@semafore-inc/client`, exactly as they do to a Python agent.

## Differences from the Python SDK

- Tools declare their arguments as JSON Schema; TypeScript has no runtime type hints.
- Tasks are named after their function (`agent.task(fn, name)` names one explicitly). Two
  different functions cannot share a name.
- Every call into agent code gets `ctx.signal`, aborted when the runtime drops the call
  (an interrupt cancels the turn, a newer read makes a task obsolete, the session ends).
- WebRTC turns on as in Python when the platform sets `SEMA_WEBRTC_ICE_UDP_PORT` (not yet
  exercised from Node). Not yet available here: speech, voice activity detection,
  transcribers, realtime models, durable actions and world streams. Use the Python SDK for
  those for now.

## Installing and building

`npm install @semafore-inc/runtime` also installs the prebuilt kernel for your machine
(`@semafore-inc/runtime-darwin-arm64`, `-darwin-x64`, `-linux-x64-gnu`, `-linux-arm64-gnu` for
glibc 2.28 or newer, or `-win32-x64-msvc`). Elsewhere, build the kernel from source:

```bash
npm run build:native   # cargo build -p semafore-node, then installs semafore.node here
npm test
```

A source build beside the package takes precedence over the prebuilt one, and
`SEMAFORE_NODE_BINDING` over both.

## Explicit application events

When the client negotiates `app.events`, `ctx.publish("state.changed", { count: 1 })` enqueues a
bounded reliable event. Private context is never broadcast. Topics and JSON/full-frame limits
are enforced by the native reducer; a full/closed inbox or invalid/unnegotiated publication throws.
`TaskContext.publish` checks native task/dependency/deadline/turn fences at publication. Events
use normal session sequence/replay and backpressure. `ctx.requestContext` identifies the native
session and, for responsive tool calls, generation/output. It is attribution, never authorization.
