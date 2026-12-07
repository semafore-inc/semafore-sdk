// An agent whose camera handler blocks the Node event loop for 2 s. Prints its URL, then
// `hog start` and `hog end` with timestamps, so a test in another process can see whether
// the kernel answered while the loop was blocked.
import { Agent, models, serve } from "../../src/index.ts";

const agent = new Agent("busy", models.echo(50));
agent.on("obs.camera", async () => {
  const start = Date.now();
  process.stdout.write(`hog start ${start}\n`);
  while (Date.now() < start + 2000) {
    // CPU-bound
  }
  process.stdout.write(`hog end ${Date.now()}\n`);
});
const served = serve(agent, { host: "127.0.0.1", port: 0 });
process.stdout.write(`url ${served.url}\n`);
process.on("SIGTERM", () => void served.stop().then(() => process.exit(0)));
