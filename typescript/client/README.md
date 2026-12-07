# @semafore-inc/client

Browser and Node client for Semafore agents: typed turns, microphone audio, spoken replies
with playback acknowledgement, camera stills, world streams, and WebRTC (direct or through
the Semafore gateway). It works with any agent built on the Semafore Runtime, in Python
(`semafore`) or TypeScript (`@semafore-inc/runtime`).

```ts
import { connectAgent } from "@semafore-inc/client";

const conn = await connectAgent("ws://127.0.0.1:8765/agent");
conn.sendText("What's on the stove?");
console.log(await conn.reply());
conn.close();
```

Over WebRTC: `connectAgentWebRtc(url, { microphone })`. For agents hosted on Semafore,
your backend mints a session grant and the browser calls `connectHostedWebRtc` (and
`resumeHostedWebRtc` after a network drop).

Licensed under Apache-2.0.
