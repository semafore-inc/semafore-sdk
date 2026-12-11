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

## Explicit application events and capture loss

Request `Feature.appEvents` in the session's required/optional feature list to receive ordinary
reliable `app.event` frames: `payload` contains `topic`, `data`, `context_version`, and optional
`generation`. The session envelope supplies native identity, attachment epoch and replay sequence.
Only explicitly published public data is sent; private context is not automatically broadcast.

`Microphone.open(connection, { onEnded, signal })` can report unexpected audio-device loss once.
Explicit `close()` and abort release capture without invoking `onEnded`. Abort during permission
or worklet initialization still stops tracks arriving afterward. Handle opening rejection too.
