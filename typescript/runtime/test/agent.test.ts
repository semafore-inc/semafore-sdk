import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createInterface } from "node:readline";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { type AgentConnection, connectAgent, type Frame, RuntimeRefused } from "../../client/src/index.ts";
import { Agent, type Change, type Context, models, protocolVersion, runConformance, serve, type TaskContext } from "../src/index.ts";

const CONFORMANCE = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "..", "protocol", "conformance");

async function withAgent(agent: Agent, body: (url: string) => Promise<void>): Promise<void> {
  const served = serve(agent, { host: "127.0.0.1", port: 0 });
  try {
    await body(served.url);
  } finally {
    await served.stop();
  }
}

async function framesUntil(
  conn: AgentConnection,
  type: string,
  match: (f: Frame) => boolean = () => true,
): Promise<Frame[]> {
  const out: Frame[] = [];
  for await (const frame of conn) {
    out.push(frame);
    if (frame.type === type && match(frame)) {
      return out;
    }
  }
  throw new Error(`connection closed before ${type}`);
}

function payload(f: Frame): Record<string, unknown> {
  return f.payload as unknown as Record<string, unknown>;
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

test("conformance transcripts pass through the Node binding", () => {
  const reports = runConformance(CONFORMANCE);
  assert.ok(reports.length >= 5, `only ${reports.length} transcripts`);
  const failed = reports.filter((r) => !r.ok).map((r) => `${r.name}: ${r.error}`);
  assert.deepEqual(failed, []);
  assert.match(protocolVersion(), /^\d+\.\d+$/);
});

test("an echo turn streams a reply", async () => {
  await withAgent(new Agent("echo", models.echo(1)), async (url) => {
    const conn = await connectAgent(url);
    try {
      assert.ok(conn.has("text.control"));
      conn.sendText("hello there");
      assert.equal(await conn.reply(), "hello there");
    } finally {
      conn.close();
    }
  });
});

test("a tool call round-trips with its context and arguments", async () => {
  const model = models.fake([
    [{ kind: "tool_call", name: "lookup_recipe", arguments: { dish: "pancakes", servings: 2 } }],
    [{ kind: "text", text: "Recipe: {tool}" }],
  ]);
  const seen: { session?: string; args?: Record<string, unknown> } = {};
  const agent = new Agent("cook", model).tool(
    "lookup_recipe",
    {
      description: "Find a recipe.",
      parameters: {
        type: "object",
        properties: { dish: { type: "string" }, servings: { type: "integer" } },
        required: ["dish"],
      },
    },
    async (ctx, args) => {
      seen.session = ctx.sessionId;
      seen.args = args;
      return { dish: args["dish"], servings: args["servings"] };
    },
  );
  const spec = JSON.parse(agent.spec().toolsJson) as { name: string; description: string }[];
  assert.deepEqual(spec.map((t) => [t.name, t.description]), [["lookup_recipe", "Find a recipe."]]);

  await withAgent(agent, async (url) => {
    const conn = await connectAgent(url);
    try {
      conn.sendText("pancakes please");
      const reply = await conn.reply();
      assert.equal(reply, 'Recipe: {"dish":"pancakes","servings":2}');
      assert.equal(seen.session, conn.sessionId);
      assert.deepEqual(seen.args, { dish: "pancakes", servings: 2 });
    } finally {
      conn.close();
    }
  });
});

test("tools with effects and duplicate names are refused", () => {
  const agent = new Agent("x", models.echo());
  const fn = async () => null;
  assert.throws(() => agent.tool("send", { effect: "write" as "read" }, fn), /durable actions/);
  agent.tool("t", {}, fn);
  assert.throws(() => agent.tool("t", {}, fn), /already registered/);
  assert.throws(() => agent.tool("u", { parameters: { type: "string" } }, fn), /object schema/);
});

test("task names are stable and never shared", () => {
  const agent = new Agent("x", models.echo());
  async function identify(): Promise<void> {}
  assert.equal(agent.task(identify), "identify");
  assert.equal(agent.task(identify), "identify");
  const other = async function identify(): Promise<void> {};
  assert.throws(() => agent.task(other), /another task/);
  assert.equal(agent.task(other, "identify_v2"), "identify_v2");
  assert.throws(() => agent.task(async () => {}), /anonymous/);
});

function perceptionAgent(slowMs: number): Agent {
  const agent = new Agent("vision", models.echo());
  async function identify(ctx: TaskContext, args: Record<string, unknown>): Promise<void> {
    await sleep(slowMs);
    ctx.commit("scene.identified", `a ${String(args["object"])}`);
  }
  agent.on("obs.camera", async (ctx: Context, change: Change) => {
    const observed = change.observation as { object: string };
    ctx.spawn(identify, { reads: [change.key], survives: "interrupt", deadline: 5, args: { object: observed.object } });
  });
  return agent;
}

test("a perception task commits only while its read is current", async () => {
  await withAgent(perceptionAgent(300), async (url) => {
    const conn = await connectAgent(url);
    try {
      const accepted = (f: Frame) => payload(f)["state"] === "accepted";
      conn.sendJson({ object: "mug" }, "camera");
      let frames = await framesUntil(conn, "task.status", accepted);
      assert.equal(payload(frames.at(-1)!)["name"], "identify");

      // A newer frame while the task runs makes its result obsolete.
      conn.sendJson({ object: "bowl" }, "camera");
      await framesUntil(conn, "task.status", (f) => payload(f)["state"] === "running");
      conn.sendJson({ object: "plate" }, "camera");
      frames = await framesUntil(conn, "task.status", accepted);
      const states = frames.filter((f) => f.type === "task.status").map((f) => payload(f)["state"]);
      assert.ok(states.includes("obsolete"), `states: ${states.join(",")}`);
    } finally {
      conn.close();
    }
  });
});

test("a task with current reads commits its result", async () => {
  const identified: unknown[] = [];
  const agent = perceptionAgent(10).on("scene.*", async (_ctx, change) => {
    identified.push(change.value);
  });
  await withAgent(agent, async (url) => {
    const conn = await connectAgent(url);
    try {
      conn.sendJson({ object: "mug" }, "camera");
      const frames = await framesUntil(conn, "task.status", (f) => payload(f)["state"] === "accepted");
      const states = frames.filter((f) => f.type === "task.status").map((f) => payload(f)["state"]);
      assert.deepEqual(states.at(-1), "accepted");
      assert.ok(!states.includes("obsolete") && !states.includes("failed"), `states: ${states.join(",")}`);
      for (let i = 0; i < 100 && identified.length === 0; i += 1) {
        await sleep(5);
      }
      assert.deepEqual(identified, ["a mug"]);
    } finally {
      conn.close();
    }
  });
});

test("an interrupt stays fast while a handler blocks the event loop", async () => {
  // The agent runs in its own process; its camera handler blocks that process's event loop
  // for 2 s. The kernel runs on its own threads, so the interrupt is still acked at once.
  const child = spawn(process.execPath, [join(dirname(fileURLToPath(import.meta.url)), "fixtures", "busy_agent.ts")], {
    stdio: ["ignore", "pipe", "inherit"],
  });
  const lines: string[] = [];
  const waiters: (() => void)[] = [];
  createInterface({ input: child.stdout }).on("line", (line) => {
    lines.push(line);
    waiters.splice(0).forEach((w) => w());
  });
  const line = async (prefix: string): Promise<string> => {
    for (;;) {
      const found = lines.find((l) => l.startsWith(prefix));
      if (found !== undefined) {
        return found.slice(prefix.length);
      }
      await new Promise<void>((r) => waiters.push(r));
    }
  };
  try {
    const conn = await connectAgent(await line("url "));
    try {
      conn.sendJson({ object: "anything" }, "camera");
      await line("hog start ");
      conn.sendText("one two three four five six seven eight nine ten");
      await framesUntil(conn, "output.delta");
      const started = performance.now();
      const command = conn.interrupt();
      const frames = await framesUntil(conn, "command.ack", (f) => payload(f)["command_id"] === command);
      const latency = performance.now() - started;
      assert.ok(!lines.some((l) => l.startsWith("hog end ")), "the hog was not running during the interrupt");
      assert.ok(frames.some((f) => f.type === "output.invalidated"));
      assert.ok(latency < 250, `interrupt took ${latency.toFixed(1)} ms while the loop was blocked`);
      console.log(`interrupt latency with a blocked event loop: ${latency.toFixed(1)} ms`);
    } finally {
      conn.close();
    }
  } finally {
    child.kill("SIGTERM");
  }
});

test("an unsupported required feature is refused", async () => {
  await withAgent(new Agent("x", models.echo()), async (url) => {
    await assert.rejects(connectAgent(url, { required: ["audio.duplex"] }), (e: unknown) => {
      assert.ok(e instanceof RuntimeRefused);
      assert.equal(e.code, "unsupported_required_feature");
      return true;
    });
  });
});

test("handlers see committed values and snapshots", async () => {
  const agent = new Agent("state", models.echo());
  const seen: unknown[] = [];
  agent.on("obs.*", async (ctx, change) => {
    ctx.commit("agent.last", change.observation);
    // Commits are applied by the session driver, so the value shows up shortly after.
    for (let i = 0; i < 100 && ctx.get("agent.last") === undefined; i += 1) {
      await sleep(5);
    }
    seen.push(ctx.get("agent.last"), Object.keys(ctx.snapshot()).includes("agent.last"));
  });
  await withAgent(agent, async (url) => {
    const conn = await connectAgent(url);
    try {
      conn.sendJson({ n: 1 }, "sensor");
      for (let i = 0; i < 100 && seen.length < 2; i += 1) {
        await sleep(20);
      }
      assert.deepEqual(seen, [{ n: 1 }, true]);
    } finally {
      conn.close();
    }
  });
});

test("an interrupt aborts the signal of a tool call in flight", async () => {
  const model = models.fake([[{ kind: "tool_call", name: "slow_lookup", arguments: {} }], [{ kind: "text", text: "done" }]]);
  const seen: { started?: boolean; aborted?: boolean } = {};
  const agent = new Agent("slow", model).tool("slow_lookup", {}, async (ctx) => {
    seen.started = true;
    seen.aborted = await new Promise<boolean>((resolve) => {
      const timer = setTimeout(() => resolve(false), 5000);
      ctx.signal.addEventListener("abort", () => {
        clearTimeout(timer);
        resolve(true);
      });
    });
    return null;
  });
  await withAgent(agent, async (url) => {
    const conn = await connectAgent(url);
    try {
      conn.sendText("look it up");
      for (let i = 0; i < 200 && seen.started !== true; i += 1) {
        await sleep(5);
      }
      assert.equal(seen.started, true, "the tool never started");
      // No output frame has arrived yet, so name the first turn's generation explicitly.
      const command = conn.interrupt(1);
      const frames = await framesUntil(conn, "command.ack", (f) => payload(f)["command_id"] === command);
      assert.equal((payload(frames.at(-1)!)["result"] as { status: string }).status, "applied");
      for (let i = 0; i < 200 && seen.aborted === undefined; i += 1) {
        await sleep(5);
      }
      assert.equal(seen.aborted, true);
    } finally {
      conn.close();
    }
  });
});

test("application events explicitly publish bounded public state with native session attribution", async () => {
  const agent = new Agent("events", models.echo());
  const ids: string[] = [];
  agent.on("obs.control", async (ctx, change) => {
    ids.push(ctx.requestContext.session_id);
    ctx.commit("private.secret", "never auto published");
    ctx.publish("state.changed", change.observation);
  });
  await withAgent(agent, async (url) => {
    const conn = await connectAgent(url, { required: ["text.control", "app.events"] });
    try {
      conn.sendJson({ count: 1 }, "control");
      const fs = await framesUntil(conn, "app.event");
      const event = fs.at(-1)!;
      if (event.type !== "app.event") throw new Error("expected app.event");
      assert.equal(event.session_id, conn.sessionId);
      assert.deepEqual(payload(event)["data"], { count: 1 });
      assert.equal(payload(event)["topic"], "state.changed");
      assert.deepEqual(ids, [conn.sessionId]);
      assert.ok(!JSON.stringify(fs).includes("never auto published"));
    } finally { conn.close(); }
  });
});
