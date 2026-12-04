"""Drives the kitchen helper with synthetic camera frames and a few user turns."""

from __future__ import annotations

import argparse
import asyncio

from semafore.client import connect_agent

FRAMES = [["bowl", "spoon"], ["bowl", "spoon"], ["bowl", "whisk", "eggs"]]


async def main(url: str) -> None:
    """Sends camera frames and turns, then interrupts a long answer."""
    async with await connect_agent(url) as conn:
        print(f"attached: {conn.session_id} features={conn.features}")

        async def show() -> None:
            async for f in conn:
                p = f.get("payload", {})
                if f["type"] == "output.delta":
                    print(p["text"], end="", flush=True)
                elif f["type"] == "output.completed":
                    print()
                elif f["type"] == "output.invalidated":
                    print(f"  [invalidated generation {p['generation']}: {p['reason']}]")
                elif f["type"] == "task.status":
                    print(
                        f"  · {p['task_id']} {p['name'].rsplit('.', 1)[-1]}: {p['state']}"
                        + (f" ({p['reason']})" if p.get("reason") else "")
                    )

        printer = asyncio.create_task(show())
        for labels in FRAMES:
            conn.send_json({"labels": labels}, track="camera")
            await asyncio.sleep(0.2)
        await asyncio.sleep(1.0)
        conn.send_text("what do I need for pancakes?")
        await asyncio.sleep(1.0)
        conn.send_text("tell me a long story about whisking eggs very slowly please")
        await asyncio.sleep(0.4)
        conn.interrupt()
        await asyncio.sleep(1.0)
        printer.cancel()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("url", nargs="?", default="ws://127.0.0.1:8765/agent")
    asyncio.run(main(parser.parse_args().url))
