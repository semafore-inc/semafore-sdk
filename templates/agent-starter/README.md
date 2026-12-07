# Agent starter

A minimal Semafore Runtime agent that deploys with the existing `sema-app deploy` flow.

```bash
# Locally (from sdk/python, with the package installed):
semafore dev ../templates/agent-starter/agent.py
semafore chat ws://127.0.0.1:8765/agent

# Container, built from this directory as sema-app does:
./vendor-sdk.sh                      # until semafore is on PyPI
docker build --platform linux/amd64 -t agent-starter .
docker run --rm -p 8765:8765 agent-starter

# Behind the local Semafore gateway, then deployed:
sema-app run
sema-app deploy
```

`app.json` follows the managed-app contract: WebSocket on `/agent`, health on `/health`, one
session per replica, restart after each session. Replace `image` with the pushed digest before
deploying. Set `SEMAFORE_MODEL` (and `SEMAFORE_BASE_URL`, `OPENAI_API_KEY`) as app secrets to
use a real model; without them the agent echoes. On Semafore the gateway supplies the session
ID and attachment epoch through `X-Semaphore-Resident-*` headers.

Leave the gateway's `session.playback_accounting` off for Semafore runtimes. The runtime keeps
its own playback ledger through `playback.ack`, and its resident endpoint refuses gateway
playback accounting with 422 (ADR-079 describes that gateway mode for apps without the SDK).
`session.resident_reconnect` is fine: the runtime implements ADR-077 reattach with replay.

**WebRTC.** Deploy with `app.webrtc.json` instead (copy it over `app.json`): protocol
`webrtc`, signaling on `/signal`, ICE on UDP `ice_udp_port`, resident reconnect on. The
platform sets `SEMA_WEBRTC_ICE_UDP_PORT` and the advertised address, which turns the runtime's
WebRTC transport on; the same agent code serves both. Browsers attach with
`connectHostedWebRtc({gateway, app, grant, microphone})` from `@semafore-inc/client`, which
admits through the gateway, uses the platform's TURN relay and keeps a resume grant;
`resumeHostedWebRtc(conn)` reattaches after a lost network and replays what was missed.

Durable actions (`@agent.action`) record proposals and outcomes in an `ActionStore`: a SQLite
file for a single runtime, or a `postgres://` URL (verified TLS unless `sslmode=disable`;
`sslrootcert=` adds a CA bundle) when several runtimes of the app must share one record.
Any other SQLAlchemy URL (`mysql+pymysql://...`, with `pip install 'semafore[sql]'` and the
driver) works the same way, and `ActionStore(backend=...)` takes your own storage class from
`semafore.stores`; check one with `semafore.testing.check_store_backend` before relying on it.
Stores from before 2026-12-05 used other tables and are not migrated: drain or reconcile
their unresolved actions first.
