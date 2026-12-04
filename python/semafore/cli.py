"""The ``semafore`` command: run an agent locally, chat with it, run conformance."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import sys
from pathlib import Path

from .agent import Agent
from .client import RuntimeRefused, connect_agent
from .runner import run
from .testing import run_conformance


def load_agent(path: str, attr: str | None) -> Agent:
    """Imports ``path`` and returns its agent (``attr``, or the only :class:`Agent`)."""
    file = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(file.stem, file)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[file.stem] = module
    sys.path.insert(0, str(file.parent))
    spec.loader.exec_module(module)
    if attr:
        agent = getattr(module, attr, None)
        if not isinstance(agent, Agent):
            raise SystemExit(f"{path} has no Agent named {attr!r}")
        return agent
    agents = [v for v in vars(module).values() if isinstance(v, Agent)]
    if len(agents) != 1:
        raise SystemExit(f"{path} defines {len(agents)} agents; choose one with --agent")
    return agents[0]


async def chat(url: str) -> None:
    """A line-based chat: each line is a user turn; an empty line interrupts."""
    try:
        conn = await connect_agent(url)
    except RuntimeRefused as e:
        raise SystemExit(f"refused: {e}") from e
    print(f"attached to {conn.session_id}; type a message, or an empty line to interrupt")
    loop = asyncio.get_running_loop()

    async def printer() -> None:
        async for frame in conn:
            kind, p = frame["type"], frame.get("payload", {})
            if kind == "output.delta":
                print(p["text"], end="", flush=True)
            elif kind == "output.completed":
                print()
            elif kind == "output.invalidated":
                print(f" [interrupted: {p['reason']}]")
            elif kind == "task.status":
                print(f"\n  · task {p['task_id']} {p['name']}: {p['state']}")
            elif kind == "runtime.error":
                print(f"\n  ! {p['code']}: {p['message']}")
            elif kind == "transport.closed":
                print(f"\n  closed: {p.get('reason') or frame.get('reason', '')}")

    task = asyncio.create_task(printer())
    try:
        while True:
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                break
            if line.strip():
                conn.send_text(line.strip())
            else:
                conn.interrupt()
    finally:
        conn.close()
        task.cancel()


def main(argv: list[str] | None = None) -> None:
    """Entry point of the `semafore` command."""
    parser = argparse.ArgumentParser(prog="semafore", description="Semafore Runtime tools")
    sub = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("dev", "run an agent file locally (loopback only unless SEMAFORE_HOST is set)"),
        ("serve", "run an agent file in a container (set SEMAFORE_HOST=0.0.0.0)"),
    ):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("path")
        cmd.add_argument("--agent", help="name of the Agent variable, if the file has several")
        cmd.add_argument("--host")
        cmd.add_argument("--port", type=int)

    talk = sub.add_parser("chat", help="chat with a running agent")
    talk.add_argument("url", nargs="?", default="ws://127.0.0.1:8765/agent")

    conf = sub.add_parser("conformance", help="run conformance transcripts against the kernel")
    conf.add_argument("directory")

    args = parser.parse_args(argv)
    if args.command in ("dev", "serve"):
        run(load_agent(args.path, args.agent), host=args.host, port=args.port)
    elif args.command == "chat":
        asyncio.run(chat(args.url))
    elif args.command == "conformance":
        reports = run_conformance(args.directory)
        for r in reports:
            print(
                f"{'PASS' if r['ok'] else 'FAIL'} {r['name']}"
                + ("" if r["ok"] else f": {r['error']}")
            )
        if not reports or not all(r["ok"] for r in reports):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
