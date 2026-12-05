"""Semafore Runtime: build realtime multimodal agents.

import semafore as sf

agent = sf.Agent("helper", sf.models.openai_compatible("gpt-4o-mini"))

@agent.tool
async def lookup(name: str) -> dict: ...

sf.run(agent)
"""

from . import client, models, testing, vad
from .agent import Agent, Change, Context, Image, Models, TaskContext, Utterance
from .runner import run, serve

__all__ = [
    "Agent",
    "Change",
    "Context",
    "Image",
    "Models",
    "TaskContext",
    "Utterance",
    "client",
    "models",
    "run",
    "serve",
    "testing",
    "vad",
]
