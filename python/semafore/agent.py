"""The high-level agent API: tools, change handlers and background tasks."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from . import _native
from . import actions as _actions
from . import worlds as _worlds
from ._schema import parameters_schema
from .models import Model, Realtime, Speech
from .provider import ProviderContext, Transcriber
from .vad import Vad

__all__ = ["Agent", "Change", "Context", "Image", "Models", "TaskContext", "Utterance"]

Lane = Literal["control", "responsive", "perception", "background"]
Survives = Literal["turn", "interrupt", "detach"]
Handler = Callable[["Context", "Change"], Awaitable[None]]
TaskFn = Callable[..., Awaitable[None]]


@dataclass(frozen=True)
class Utterance:
    """Speech detected on an input audio track, handed to ``@agent.transcriber``.

    ``pcm`` is mono signed 16-bit little-endian audio at ``sample_rate`` Hz (16 kHz). It
    covers the speech plus about 300 ms before it. ``start`` and ``end`` are seconds on the
    track's clock.
    """

    track_id: str
    pcm: bytes
    sample_rate: int
    start: float
    end: float
    context: ProviderContext | None = None

    @property
    def duration(self) -> float:
        """Seconds of detected speech."""
        return self.end - self.start


TranscribeFn = Callable[["Context", Utterance], Awaitable[str | None]]


@dataclass(frozen=True)
class Image:
    """A camera still from a ``video.input`` track, as returned by :meth:`Context.image`.

    ``data`` is the encoded image exactly as the client sent it (``codec`` is ``jpeg``,
    ``png`` or ``webp``). ``captured_at_ms`` is on the client's clock for that track.
    """

    track_id: str
    seq: int
    captured_at_ms: int
    codec: str
    data: bytes

    @property
    def media_type(self) -> str:
        """IANA media type, such as ``image/jpeg``."""
        return f"image/{self.codec}"


@dataclass(frozen=True)
class Change:
    """A committed context change."""

    key: str
    version: int
    context_version: int
    value: Any

    @property
    def observation(self) -> Any:
        """For ``obs.*`` keys, the observation payload.

        That is text, the JSON value, or for a camera still its description
        (``{"kind": "image", "codec", "bytes"}``; read the image with :meth:`Context.image`).
        """
        data = self.value.get("data") if isinstance(self.value, dict) else None
        if not isinstance(data, dict):
            return None
        kind = data.get("kind")
        if kind == "text":
            return data.get("text")
        if kind == "image":
            return data
        return data.get("value")


@dataclass(frozen=True)
class Models:
    """Models available to handlers and tasks."""

    fast: Model
    slow: Model
    extra: Mapping[str, Model] = field(default_factory=dict)

    def __getitem__(self, name: str) -> Model:
        """A model by role (`fast`, `slow`) or extra name."""
        if name in ("fast", "slow"):
            return getattr(self, name)
        return self.extra[name]


def _matches(pattern: str, key: str) -> bool:
    if pattern.endswith("*"):
        return key.startswith(pattern[:-1])
    return pattern == key


@dataclass(frozen=True)
class _Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    takes_ctx: bool
    parameters: dict[str, Any]

    def spec(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}

    async def invoke(self, ctx: Context, args: dict[str, Any]) -> Any:
        call_args = (ctx,) if self.takes_ctx else ()
        if inspect.iscoroutinefunction(self.fn):
            return await self.fn(*call_args, **args)
        # Synchronous tools run off the loop so they cannot stall other handlers.
        return await asyncio.to_thread(self.fn, *call_args, **args)


def _takes_ctx(fn: Callable[..., Any]) -> bool:
    params = list(inspect.signature(fn).parameters.values())
    if not params:
        return False
    first = params[0]
    ann = first.annotation
    return (
        first.name == "ctx"
        or (isinstance(ann, type) and issubclass(ann, Context))
        or ann in ("Context", "sf.Context")
    )


class Context:
    """What handlers see of their session.

    ``commit`` here is unconditional: use it for perception and agent state. Results that
    depend on what a task read go through :meth:`TaskContext.commit`, which is fenced.
    """

    def __init__(self, agent: Agent, session: _native.Session) -> None:
        """Wraps a native session for one handler call."""
        self._agent = agent
        self._session = session

    @property
    def session_id(self) -> str:
        """The session this context belongs to."""
        return self._session.session_id

    @property
    def request_context(self) -> ProviderContext:
        """Attribution from this native handle, for explicit model calls in handlers/tasks."""
        value = ProviderContext.from_mapping(json.loads(self._session.request_context))
        assert value is not None
        return value

    def publish(self, topic: str, data: Any) -> None:
        """Enqueues an explicit ``app.event``; requires negotiated ``app.events``.

        Raises on invalid topic/size, a full inbox or a closed session. Publication uses
        the native sequence/replay path. Private committed context is never broadcast.
        """
        self._session.publish(topic, json.dumps(data))

    @property
    def models(self) -> Models:
        """Models available to this agent."""
        return self._agent.models

    def get(self, key: str, default: Any = None) -> Any:
        """The latest committed value of `key`."""
        raw = self._session.get(key)
        return default if raw is None else json.loads(raw)

    def snapshot(self) -> dict[str, Any]:
        """Every committed key and value."""
        return json.loads(self._session.snapshot())

    def image(self, track_id: str = "camera") -> Image | None:
        """The camera still currently recorded as ``obs.<track_id>``.

        ``None`` when the track has no accepted still yet, or newer stills have replaced it
        (the runtime keeps only the last few per track).
        """
        found = self._session.image(track_id)
        if found is None:
            return None
        seq, captured_at_ms, codec, data = found
        return Image(track_id, seq, captured_at_ms, codec, data)

    def commit(self, key: str, value: Any) -> None:
        """Writes `key` unconditionally."""
        self._session.commit(key, json.dumps(value))

    def spawn(
        self,
        fn: TaskFn,
        *,
        reads: tuple[str, ...] | list[str] = (),
        lane: Lane = "background",
        survives: Survives = "turn",
        deadline: float | None = None,
        **args: Any,
    ) -> None:
        """Starts ``fn(ctx, **args)`` as a task.

        Its result is committed only if every key in ``reads`` is unchanged when it finishes.
        ``survives="turn"`` (the default) cancels it when the user's turn is interrupted or
        superseded; ``"interrupt"`` keeps it running. ``deadline`` is in seconds.
        """
        name = self._agent.task(fn)
        deadline_ms = None if deadline is None else max(1, int(deadline * 1000))
        self._session.spawn(name, list(reads), lane, survives, deadline_ms, json.dumps(args))


class TaskContext(Context):
    """Context inside a spawned task. ``commit`` is fenced on the task's reads."""

    def __init__(
        self, agent: Agent, session: _native.Session, task_id: str, deps: list[dict[str, Any]]
    ) -> None:
        """Wraps a native session for one task run."""
        super().__init__(agent, session)
        self.task_id = task_id
        self.deps = deps
        self._result: tuple[str, Any] | None = None

    def commit(self, key: str, value: Any) -> None:
        """Commits ``value`` when the task finishes, if its reads are still current.

        One commit per task; otherwise the result is dropped as obsolete.
        """
        if self._result is not None:
            raise RuntimeError("a task commits at most one result")
        self._result = (key, value)

    def publish(self, topic: str, data: Any) -> None:
        """Publishes only while this native task/deadline/turn/dependencies remain current.

        Fencing is checked when the reducer processes the publication, not when Python
        checks a flag. It does not promise that the task will subsequently complete.
        """
        self._session.publish(topic, json.dumps(data), self.task_id)


class Agent:
    """A realtime agent.

    ``model`` (also ``models.fast``) answers the user and calls tools. ``slow`` is for
    background tasks and defaults to ``model``.
    """

    def __init__(
        self,
        name: str,
        model: Model,
        *,
        instructions: str = "",
        slow: Model | None = None,
        models: Mapping[str, Model] | None = None,
        speech: Speech | None = None,
        vad: Vad | None = None,
        realtime: Realtime | None = None,
        transcriber: Transcriber | None = None,
        action_store: _actions.ActionStore | None = None,
        world: _worlds.World | _worlds.WorldProvider | None = None,
    ) -> None:
        """Creates an agent; register tools, handlers and tasks before running it.

        With ``speech``, replies are spoken to clients that negotiate ``audio.output``. ``vad``
        detects speech on microphone tracks; the default energy detector needs no model but
        takes any steady sound for speech (see :func:`semafore.vad.silero`).

        With ``realtime``, a realtime duplex model answers every turn: it hears each utterance
        and speaks the reply, and ``model``, ``speech`` and any transcriber are not used for
        turns. Turn taking (speech detection, echo cancellation, barge-in) stays with the
        runtime.

        ``transcriber`` turns utterances into text, for example ``sf.models.deepgram()``; it
        is the same as registering a function with :meth:`transcriber`.

        ``action_store`` records durable actions (see :meth:`action`); an agent with actions
        needs one.

        ``world`` streams a world model to clients that negotiate ``world.stream`` (see
        :mod:`semafore.worlds`); they steer it with actions while the conversation goes on.
        """
        if realtime is not None and speech is not None:
            raise ValueError("give either speech or realtime: a realtime model speaks itself")
        self.name = name
        self.instructions = instructions
        self.models = Models(fast=model, slow=slow or model, extra=dict(models or {}))
        self.speech = speech
        self.vad = vad
        self.realtime = realtime
        self.world = _worlds.World(world) if isinstance(world, _worlds.WorldProvider) else world
        self._tools: dict[str, _Tool] = {}
        self._actions: dict[str, _actions.Action] = {}
        self.action_store = action_store
        self._handlers: list[tuple[str, Handler]] = []
        self._tasks: dict[str, TaskFn] = {}
        self._transcriber: Callable[[Context, Utterance], Awaitable[str | None]] | None = None
        self._log = logging.getLogger(f"semafore.agent.{name}")
        if transcriber is not None:
            self.transcriber(transcriber)

    # ---- registration --------------------------------------------------------------------

    def tool(
        self,
        fn: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
        effect: Literal["read", "write"] = "read",
    ) -> Any:
        """Registers a tool the model may call. Parameters come from type hints.

        Tools read; anything with an effect in the world is an :meth:`action`, which runs at
        most once and only after authorization.
        """
        if effect != "read":
            raise TypeError("tools with effects are actions: use @agent.action")

        def register(f: Callable[..., Any]) -> Callable[..., Any]:
            takes_ctx = _takes_ctx(f)
            tool = _Tool(
                name=name or f.__name__,
                description=description or inspect.getdoc(f) or "",
                fn=f,
                takes_ctx=takes_ctx,
                parameters=parameters_schema(f, 1 if takes_ctx else 0),
            )
            if tool.name in self._actions:
                raise ValueError(f"{tool.name!r} is already registered")
            self._tools[tool.name] = tool
            return f

        return register(fn) if fn is not None else register

    def action(
        self,
        fn: Callable[..., Awaitable[Any]] | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
        policy: _actions.Policy = "confirm",
        depends_on: tuple[str, ...] | list[str] = (),
        idempotency_window: float | None = None,
        schema_version: int = 1,
    ) -> Any:
        """Registers a durable action: an effect the model may propose but never runs itself.

        The executor is ``async def (ctx: sf.actions.ActionContext, **arguments)``; its other
        parameters become the argument schema (no extra fields allowed). Pass
        ``ctx.effect_key`` to providers that deduplicate. ``policy`` is ``"confirm"`` (a decision
        signed by your backend) or ``sf.actions.Permit("policy-v1")``. A newer version of any
        ``depends_on`` key before the action is claimed cancels it. ``idempotency_window``
        (seconds) declares that the provider applies a repeated request with the same key at
        most once within that window, which allows retries after a lost reply.

        Returns an :class:`~semafore.actions.Action`; register its readback with
        ``@my_action.readback``.
        """

        def register(f: Callable[..., Awaitable[Any]]) -> _actions.Action:
            return _actions.register(
                self,
                f,
                name=name,
                description=description,
                policy=policy,
                depends_on=depends_on,
                idempotency_window=idempotency_window,
                schema_version=schema_version,
            )

        return register(fn) if fn is not None else register

    def on(self, pattern: str) -> Callable[[Handler], Handler]:
        """Calls the handler whenever a matching key changes.

        ``pattern`` is a key (``"obs.camera"``), a prefix ending in ``*``, or ``"*"``.
        """

        def register(fn: Handler) -> Handler:
            if not inspect.iscoroutinefunction(fn):
                raise TypeError("change handlers must be async functions")
            self._handlers.append((pattern, fn))
            return fn

        return register

    def transcriber(self, fn: TranscribeFn | Transcriber) -> Any:
        """Turns each detected utterance on an audio track into user text.

        Takes an async function ``(ctx, utterance)`` (usable as a decorator) or a
        :class:`~semafore.models.Transcriber` such as ``sf.models.deepgram()``.
        Returning text starts a user turn, exactly like a typed message; returning ``None``
        or blank text ignores the utterance. Without a transcriber, speech is still detected,
        reported (``input.speech``) and interrupts the agent, but never becomes a turn.
        """
        if isinstance(fn, Transcriber):
            service = fn

            async def transcribe(ctx: Context, utterance: Utterance) -> str | None:
                return await service.transcribe(utterance)

            self.transcriber(transcribe)
            return fn
        if not inspect.iscoroutinefunction(fn):
            raise TypeError("the transcriber must be an async function")
        if self._transcriber is not None:
            raise ValueError("an agent has one transcriber")
        self._transcriber = fn
        return fn

    def task(self, fn: TaskFn) -> str:
        """Registers ``fn`` as a task and returns its name. ``spawn`` does this for you."""
        if not inspect.iscoroutinefunction(fn):
            raise TypeError("tasks must be async functions")
        name = f"{fn.__module__}.{fn.__qualname__}"
        self._tasks.setdefault(name, fn)
        return name

    # ---- runtime glue (called by the Rust runtime on the agent's loop) ------------------

    def _spec(
        self, loop: asyncio.AbstractEventLoop, revision: str | None = None
    ) -> _native.AgentSpec:
        tools = json.dumps([t.spec() for t in self._tools.values()])
        watched = sorted({p for p, _ in self._handlers})
        if self._actions and self.action_store is None:
            raise ValueError(
                "this agent declares actions: give it Agent(..., action_store=sf.ActionStore(...))"
            )
        actions = json.dumps([a.spec() for a in self._actions.values()])
        store = self.action_store._native if self.action_store is not None else None
        return _native.AgentSpec(
            self.models.fast._bind(loop),
            self,
            loop,
            self.instructions,
            tools,
            watched,
            revision,
            self._transcriber is not None,
            self.speech._bind(loop) if self.speech is not None else None,
            self.vad._native if self.vad is not None else None,
            self.realtime._native if self.realtime is not None else None,
            actions,
            store,
            self.world._bind(loop) if self.world is not None else None,
        )

    async def _transcribe(
        self,
        track_id: str,
        pcm: bytes,
        sample_rate: int,
        start_us: int,
        end_us: int,
        session: _native.Session,
    ) -> str:
        if self._transcriber is None:
            return json.dumps(None)
        utterance = Utterance(
            track_id,
            pcm,
            sample_rate,
            start_us / 1e6,
            end_us / 1e6,
            Context(self, session).request_context,
        )
        try:
            text = await self._transcriber(Context(self, session), utterance)
        except Exception:
            self._log.exception("transcriber failed on %s", track_id)
            raise
        if text is not None and not isinstance(text, str):
            raise TypeError("the transcriber must return str or None")
        return json.dumps(text)

    async def _call_tool(self, name: str, args_json: str, session: _native.Session) -> str:
        tool = self._tools.get(name)
        if tool is None:
            raise LookupError(f"unknown tool {name!r}")
        args = json.loads(args_json) if args_json.strip() else {}
        if not isinstance(args, dict):
            raise TypeError("tool arguments must be a JSON object")
        try:
            result = await tool.invoke(Context(self, session), args)
        except Exception:
            self._log.exception("tool %s failed", name)
            raise
        return json.dumps(result, default=str)

    async def _execute_action(self, name: str, request_json: str, session: _native.Session) -> str:
        action = self._actions.get(name)
        if action is None:
            return json.dumps({"kind": "rejected", "reason": f"unknown action {name!r}"})
        request = json.loads(request_json)
        ctx = _actions.ActionContext(Context(self, session), request)
        outcome = await action.execute(ctx, request["arguments"])
        if outcome["kind"] == "unknown":
            self._log.warning("action %s (%s): %s", name, ctx.action_id, outcome["reason"])
        return json.dumps(outcome)

    async def _readback_action(self, name: str, effect_key: str, session: _native.Session) -> str:
        action = self._actions.get(name)
        if action is None:
            return json.dumps({"kind": "unavailable"})
        request = {
            "action_id": "",
            "tenant": self.action_store.tenant if self.action_store else "",
            "schema_version": action.schema_version,
            "effect_key": effect_key,
            "attempt": 0,
        }
        ctx = _actions.ActionContext(Context(self, session), request)
        return json.dumps(await action.read_back(ctx))

    async def _on_change(
        self,
        key: str,
        version: int,
        context_version: int,
        value_json: str,
        session: _native.Session,
    ) -> None:
        change = Change(key, version, context_version, json.loads(value_json))
        ctx = Context(self, session)
        for pattern, fn in self._handlers:
            if not _matches(pattern, key):
                continue
            try:
                await fn(ctx, change)
            except Exception:
                self._log.exception("handler for %s failed on %s", pattern, key)

    async def _run_task(
        self, task_id: str, name: str, args_json: str, deps_json: str, session: _native.Session
    ) -> str:
        fn = self._tasks.get(name)
        if fn is None:
            return json.dumps({"kind": "failed", "reason": f"unknown task {name!r}"})
        args = json.loads(args_json)
        ctx = TaskContext(self, session, task_id, json.loads(deps_json))
        try:
            await fn(ctx, **(args or {}))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._log.exception("task %s (%s) failed", name, task_id)
            return json.dumps({"kind": "failed", "reason": f"{type(e).__name__}: {e}"})
        if ctx._result is None:
            return json.dumps({"kind": "done"})
        key, value = ctx._result
        return json.dumps({"kind": "commit", "key": key, "value": value}, default=str)
