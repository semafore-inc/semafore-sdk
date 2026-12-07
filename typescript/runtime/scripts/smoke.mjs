// Release smoke test for a built kernel (SEMAFORE_NODE_BINDING points at it): loads it, runs
// every conformance transcript, and answers one echo turn over a real socket.
import assert from "node:assert/strict";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { connectAgent } from "../../client/src/index.ts";
import { Agent, bindingPath, models, protocolVersion, runConformance, serve } from "../src/index.ts";

const here = dirname(fileURLToPath(import.meta.url));
const reports = runConformance(join(here, "..", "..", "..", "protocol", "conformance"));
const failed = reports.filter((r) => !r.ok);
assert.ok(reports.length > 0, "no conformance transcripts found");
assert.deepEqual(failed, [], "conformance transcripts failed");

const served = serve(new Agent("smoke", models.echo()), { host: "127.0.0.1", port: 0 });
try {
  const conn = await connectAgent(served.url);
  conn.sendText("release smoke");
  assert.equal(await conn.reply(), "release smoke");
  conn.close();
} finally {
  await served.stop();
}
console.log(`${bindingPath()}: protocol ${protocolVersion()}, ${reports.length} transcripts and an echo turn passed`);
