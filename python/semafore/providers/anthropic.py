"""Claude through the Anthropic Messages API, on the official ``anthropic`` SDK.

One streaming request per reply: text is yielded as it arrives and tool calls once their
input is complete (the runtime runs tools between rounds, so nothing is gained by streaming
their input). Claude's thinking is never shown, but every assistant turn's full content,
thinking blocks included, is kept and sent back unchanged when the runtime's history still
holds that turn as it was produced, as the API asks. A turn the runtime changed (an
interrupted reply trimmed to what the user heard) goes back as its text only.
"""

from __future__ import annotations

import base64
import json
import os
from collections import OrderedDict
from collections.abc import AsyncIterator
from typing import Any

from ..provider import ChatProvider, ChatRequest, Message, ProviderFailed, ToolCall

FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models that accept server-side refusal fallbacks (`fallbacks: "default"`).
FALLBACK_MODELS = frozenset(
    {
        "claude-fable-5-2",
        "claude-fable-5-1",
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-sonnet-5-5",
    }
)
# Assistant turns remembered for replay; older ones go back as text.
REMEMBERED_TURNS = 256

Block = dict[str, Any]


class Anthropic(ChatProvider):
    """A streaming Claude chat provider with tool calls and (optionally) vision."""

    tool_calls = True

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        *,
        effort: str | None = "low",
        max_tokens: int = 16_000,
        fallbacks: bool = True,
        vision: bool = True,
        api_key_env: str = "ANTHROPIC_API_KEY",
        base_url: str | None = None,
    ) -> None:
        """Configures the model. The key is read from ``api_key_env`` when a client is made."""
        if effort not in (None, "low", "medium", "high", "xhigh", "max"):
            raise ValueError("effort is low, medium, high, xhigh, max or None")
        self.name = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.fallbacks = fallbacks and model in FALLBACK_MODELS
        self.vision = vision
        self.api_key_env = api_key_env
        self.base_url = base_url
        self._client: Any = None
        self._client_key = ""
        self._turns: OrderedDict[tuple[str, ...], list[Block]] = OrderedDict()

    # ---- request ---------------------------------------------------------------------------

    def params(self, request: ChatRequest) -> dict[str, Any]:
        """Keyword arguments for ``client.beta.messages.stream``."""
        system = "\n\n".join(
            m.content for m in request.messages if m.role == "system" and m.content
        )
        params: dict[str, Any] = {
            "model": self.name,
            "max_tokens": request.max_tokens or self.max_tokens,
            "messages": self.messages(request.messages),
        }
        if system:
            params["system"] = system
        if request.tools:
            params["tools"] = [
                {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "input_schema": t.get("parameters") or {"type": "object", "properties": {}},
                }
                for t in request.tools
            ]
        if self.effort is not None:
            params["output_config"] = {"effort": self.effort}
        if self.fallbacks:
            params["betas"] = [FALLBACK_BETA]
            params["fallbacks"] = "default"
        # Sampling parameters are not sent: current Claude models reject them.
        return params

    def messages(self, history: tuple[Message, ...]) -> list[dict[str, Any]]:
        """The conversation as Messages API turns; adjacent turns of one role are merged."""
        out: list[dict[str, Any]] = []
        for m in history:
            if m.role == "system":
                continue
            role, blocks = self._blocks(m)
            if not blocks:
                continue
            if out and out[-1]["role"] == role:
                out[-1]["content"].extend(blocks)
            else:
                out.append({"role": role, "content": blocks})
        return out

    def _blocks(self, m: Message) -> tuple[str, list[Block]]:
        if m.role == "tool":
            result: Block = {
                "type": "tool_result",
                "tool_use_id": m.tool_call_id or "",
                "content": m.content,
            }
            return "user", [result]
        if m.role == "assistant":
            remembered = self._turns.get(_turn_key(m.content, m.tool_calls))
            if remembered is not None:
                return "assistant", [dict(b) for b in remembered]
            blocks: list[Block] = []
            if m.content:
                blocks.append({"type": "text", "text": m.content})
            for c in m.tool_calls:
                blocks.append(
                    {"type": "tool_use", "id": c.id, "name": c.name, "input": _arguments(c)}
                )
            return "assistant", blocks
        blocks = []
        if self.vision:
            for image in m.images:
                blocks.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": image.media_type,
                            "data": base64.b64encode(image.data).decode("ascii"),
                        },
                    }
                )
        if m.content:
            blocks.append({"type": "text", "text": m.content})
        return "user", blocks

    # ---- response --------------------------------------------------------------------------

    async def stream(self, request: ChatRequest) -> AsyncIterator[str | ToolCall]:
        """Streams one reply: text deltas, then the tool calls it made."""
        client = self.client()
        async with client.beta.messages.stream(**self.params(request)) as stream:
            async for event in stream:
                if event.type == "text":
                    yield event.text
            final = await stream.get_final_message()
        if final.stop_reason == "refusal":
            raise ProviderFailed("Claude declined to answer this request")
        content = [_block(b) for b in final.content]
        text = "".join(b.get("text", "") for b in content if b.get("type") == "text")
        calls = tuple(
            ToolCall(b["id"], b["name"], json.dumps(b.get("input") or {}))
            for b in content
            if b.get("type") == "tool_use"
        )
        self._remember(_turn_key(text, calls), content)
        for call in calls:
            yield call

    def _remember(self, key: tuple[str, ...], content: list[Block]) -> None:
        self._turns[key] = content
        self._turns.move_to_end(key)
        while len(self._turns) > REMEMBERED_TURNS:
            self._turns.popitem(last=False)

    def client(self) -> Any:
        """The SDK client, made again only if the key in the environment changed."""
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise RuntimeError(f"set {self.api_key_env} to use Claude")
        if self._client is None or key != self._client_key:
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover - depends on the environment
                raise ImportError("Claude needs the SDK: pip install 'semafore[anthropic]'") from e
            self._client = anthropic.AsyncAnthropic(api_key=key, base_url=self.base_url)
            self._client_key = key
        return self._client

    def __repr__(self) -> str:
        """Shows the model; never the key."""
        return f"Anthropic({self.name!r}, effort={self.effort!r})"


def _turn_key(text: str, calls: tuple[ToolCall, ...]) -> tuple[str, ...]:
    """Identifies an assistant turn: its tool call IDs, or its exact text."""
    if calls:
        return ("tools", *(c.id for c in calls))
    return ("text", text)


def _arguments(call: ToolCall) -> Any:
    try:
        value = json.loads(call.arguments or "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _block(block: Any) -> Block:
    """An SDK content block as the plain dict the API takes back."""
    return block.to_dict(mode="json", exclude_unset=True)
