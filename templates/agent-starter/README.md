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
