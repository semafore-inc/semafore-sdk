"""Kitchen helper: the text form of the voice + vision demo.

A camera track sends what it sees as structured observations; the user types. The agent:
- answers turns with the fast model and can call a read-only recipe tool;
- identifies objects in the background with the slow model when the scene changes, and
  keeps only results whose camera frame is still current (the commit fence);
- can be interrupted mid-answer; no stale text reaches the client afterwards.

Run offline with scripted models:

    semafore dev examples/kitchen_helper.py
    python examples/synthetic_camera.py

Or against any OpenAI-compatible endpoint (OpenAI, vLLM, vLLM on Semafore):

    SEMAFORE_MODEL=gpt-4o-mini OPENAI_API_KEY=... semafore dev examples/kitchen_helper.py
"""

from __future__ import annotations

import os

import semafore as sf

RECIPES = {
    "pancakes": {"ingredients": ["flour", "milk", "eggs", "butter"], "minutes": 20},
    "omelette": {"ingredients": ["eggs", "butter", "salt"], "minutes": 10},
}


def make_models() -> tuple[sf.models.Model, sf.models.Model]:
    """Fast and slow models: a real endpoint if SEMAFORE_MODEL is set, else scripted."""
    name = os.environ.get("SEMAFORE_MODEL")
    if name:
        base_url = os.environ.get("SEMAFORE_BASE_URL", "https://api.openai.com/v1")
        fast = sf.models.openai_compatible(name, base_url)
        slow = sf.models.openai_compatible(os.environ.get("SEMAFORE_SLOW_MODEL", name), base_url)
        return fast, slow
    fast = sf.models.fake(
        [
            [{"kind": "tool_call", "name": "lookup_recipe", "arguments": {"dish": "pancakes"}}],
            [{"kind": "text", "text": "Here is what you need: {tool}", "delay_ms": 30}],
            [{"kind": "echo", "delay_ms": 60}],
        ]
    )
    slow = sf.models.fake([[{"kind": "text", "text": "a ceramic mixing bowl", "delay_ms": 400}]])
    return fast, slow


fast, slow = make_models()

agent = sf.Agent(
    "kitchen-helper",
    fast,
    slow=slow,
    instructions=(
        "You are a hands-free kitchen helper. Answer in one or two short sentences. "
        "Use what the camera sees (scene.*) when it helps."
    ),
)


@agent.tool
async def lookup_recipe(dish: str) -> dict:
    """Look up ingredients and cooking time for a dish."""
    return RECIPES.get(dish.lower(), {"error": f"no recipe for {dish}"})


async def identify(ctx: sf.TaskContext, labels: list[str]) -> None:
    """Slow path: name the main object precisely. Dropped if the scene changes first."""
    answer = await ctx.models.slow.complete(
        f"The camera sees: {', '.join(labels)}. Name the main object in five words or fewer."
    )
    ctx.commit("scene.identified", answer.strip())


@agent.on("obs.camera")
async def on_camera(ctx: sf.Context, change: sf.Change) -> None:
    """When the visible labels change, record them and identify the object in the background."""
    frame = change.observation or {}
    labels = frame.get("labels", [])
    if labels and labels != ctx.get("scene.labels"):
        ctx.commit("scene.labels", labels)
        ctx.spawn(identify, reads=[change.key], survives="interrupt", deadline=5.0, labels=labels)


if __name__ == "__main__":
    sf.run(agent)
