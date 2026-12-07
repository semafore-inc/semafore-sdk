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

``--live`` serves the same page on real providers instead (every turn is a paid call). The key
variables must be set in this process's environment; the demo checks only that they are set:

    --live                                  Claude + Deepgram + OpenAI speech (the default)
    --live --speech elevenlabs --voice ID   ... with ElevenLabs (or cartesia) speech
    --live --chat openai --chat-model M     ... with an OpenAI vision chat model
    --live --mode openai-realtime           OpenAI Realtime, hearing and seeing directly
    --live --mode gemini-live               Gemini Live, hearing and seeing directly

``--webrtc`` also serves WebRTC on a local UDP port; open the page with ``&transport=webrtc``
to attach over it (protocol on a data channel, microphone and replies as Opus RTP).

Set SEMAFORE_SILERO_MODEL (``make sdk-models``) to detect speech with Silero rather than energy.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import os
import threading
from pathlib import Path

from agents import CHATS, MODES, SPEECHES, LiveChoice, live_agent, offline_agent
from semafore.testing import serve_in_thread

SDK = Path(__file__).resolve().parents[2]
PAGE = "examples/browser_demo/index.html"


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
    parser.add_argument("--live", action="store_true", help="use real providers (paid)")
    parser.add_argument("--mode", choices=MODES, default="cascade")
    parser.add_argument("--chat", choices=CHATS, default="anthropic")
    parser.add_argument("--chat-model")
    parser.add_argument("--speech", choices=SPEECHES, default="openai")
    parser.add_argument("--voice")
    parser.add_argument("--webrtc", action="store_true", help="also serve WebRTC (UDP)")
    parser.add_argument("--ice-port", type=int, default=8766, help="WebRTC UDP port")
    args = parser.parse_args()
    if args.webrtc:
        # The runtime reads these when it starts; it advertises 127.0.0.1 by default.
        os.environ["SEMA_WEBRTC_ICE_UDP_PORT"] = str(args.ice_port)
    try:
        agent = (
            live_agent(LiveChoice(args.mode, args.chat, args.chat_model, args.speech, args.voice))
            if args.live
            else offline_agent()
        )
    except (ValueError, RuntimeError) as e:
        raise SystemExit(str(e)) from None
    if not (SDK / "typescript/client/dist/index.js").exists():
        raise SystemExit("build the client first: (cd typescript/client && npm run build)")
    page = serve_page(args.page_port)
    try:
        with serve_in_thread(agent, port=args.agent_port) as url:
            agent_url = url.replace("http://", "ws://")
            page_url = f"http://localhost:{args.page_port}/{PAGE}?agent={agent_url}"
            print(f"open {page_url}", flush=True)
            if args.webrtc:
                print(f"over WebRTC: {page_url}&transport=webrtc", flush=True)
            threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        page.shutdown()


if __name__ == "__main__":
    main()
