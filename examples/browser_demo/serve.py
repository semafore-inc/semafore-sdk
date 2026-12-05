"""Browser voice + vision demo: serves an agent and the demo page on localhost.

Offline (the default) uses scripted models only: no network, no keys, no cost. The reply text
says what the vision model was shown, the "voice" is a test tone, and every spoken utterance is
"transcribed" as its length, so the page exercises the microphone, speech detection, echo
cancellation, barge-in, camera stills, spoken replies and playback acknowledgement end to end.

    make -C .. sdk-py-test            # once: builds the Python package into sdk/python/.venv
    (cd typescript/client && npm run build)
    python/.venv/bin/python examples/browser_demo/serve.py

Then open the printed URL in Chrome or Safari and allow the microphone and camera. Localhost
counts as a secure origin, so no certificate is needed. Stop with Ctrl-C.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import threading
from pathlib import Path

import semafore as sf
from semafore.testing import serve_in_thread

SDK = Path(__file__).resolve().parents[2]
PAGE = "examples/browser_demo/index.html"

LONG_REPLY = (
    " Here is a long answer so you can talk over it. It keeps going for a while, sentence"
    " after sentence. Each sentence is spoken as its own chunk. When you speak, the runtime"
    " should stop me within a few hundred milliseconds. Then it keeps only what you heard."
    " If you stay quiet, I simply finish. That is the whole demo."
)


def offline_agent() -> sf.Agent:
    """Scripted vision model, tone speech and a length-only transcriber."""
    model = sf.models.fake(
        [[{"kind": "images"}, {"kind": "text", "text": LONG_REPLY, "delay_ms": 20}]],
        vision=True,
    )
    agent = sf.Agent(
        "browser-demo",
        model,
        instructions="Describe what the camera shows and answer briefly.",
        speech=sf.models.fake_speech(sample_rate=24_000, ms_per_char=45),
    )

    @agent.transcriber
    async def transcribe(ctx: sf.Context, utterance: sf.Utterance) -> str | None:
        return f"(you spoke for {utterance.duration:.1f} s)"

    return agent


def serve_page(port: int) -> http.server.ThreadingHTTPServer:
    """Serves the SDK directory read-only on localhost (the page and the built client)."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(SDK))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> None:
    """Serves until interrupted."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--agent-port", type=int, default=8765)
    parser.add_argument("--page-port", type=int, default=8770)
    args = parser.parse_args()
    if not (SDK / "typescript/client/dist/index.js").exists():
        raise SystemExit("build the client first: (cd typescript/client && npm run build)")
    page = serve_page(args.page_port)
    try:
        with serve_in_thread(offline_agent(), port=args.agent_port) as url:
            agent_url = url.replace("http://", "ws://")
            print(f"open http://localhost:{args.page_port}/{PAGE}?agent={agent_url}", flush=True)
            threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        page.shutdown()


if __name__ == "__main__":
    main()
