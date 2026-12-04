"""A starter agent. Edit the instructions, add tools, and deploy with `sema-app deploy`."""

from __future__ import annotations

import os

import semafore as sf

if os.environ.get("SEMAFORE_MODEL"):
    model = sf.models.openai_compatible(
        os.environ["SEMAFORE_MODEL"],
        os.environ.get("SEMAFORE_BASE_URL", "https://api.openai.com/v1"),
    )
else:
    model = sf.models.echo(delay_ms=20)  # offline default: echoes the user

agent = sf.Agent("agent-starter", model, instructions="You are a helpful, brief assistant.")


@agent.tool
async def current_time() -> str:
    """The current UTC time."""
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat(timespec="seconds")


if __name__ == "__main__":
    sf.run(agent)
