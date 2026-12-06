"""Durable actions: effects in the world that run at most once, after authorization.

An action is a tool the model may *propose*. Proposing validates the arguments and records
an immutable proposal; nothing runs yet. Under ``"confirm"`` (the default) the action waits
for a decision your backend signs with an Ed25519 key and the client relays over its socket
(``action.decide``); under a :class:`Permit` it is authorized at once. Then the runtime
claims it atomically and calls your executor with a stable effect key.

If the executor's outcome is unknown (reply lost, timeout), raise :class:`OutcomeUnknown`:
the runtime reads back the provider's record, retries with the same key only if you declared
an idempotency window, and otherwise records ``unknown`` for reconciliation. Raise
:class:`ActionRejected` only when the provider definitely did not apply the effect. Any other
exception is treated as unknown, never as failure.

Backend helpers: :func:`generate_key`, :func:`public_key`, :func:`sign_decision` and
:func:`digest`. The runtime only ever holds public keys (``$SEMAFORE_DECISION_KEYS``).
"""

from __future__ import annotations

import inspect
import json
import os
import secrets
import uuid
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from . import _native

if TYPE_CHECKING:
    from .agent import Agent

__all__ = [
    "Action",
    "ActionContext",
    "ActionRejected",
    "ActionStore",
    "Applied",
    "OutcomeUnknown",
    "Permit",
    "digest",
    "generate_key",
    "public_key",
    "sign_decision",
]

DECISION_KEYS_ENV = "SEMAFORE_DECISION_KEYS"


class ActionRejected(Exception):
    """The provider refused the request: the effect definitely did not happen."""


class OutcomeUnknown(Exception):
    """The effect may or may not have happened (reply lost, timeout, ambiguous error)."""


@dataclass(frozen=True)
class Permit:
    """Authorizes an action without confirmation, under a named, narrowly scoped policy."""

    policy_version: str

    def __post_init__(self) -> None:
        """Refuses an unnamed policy."""
        if not self.policy_version:
            raise ValueError("a permit needs a policy_version")


Policy = Literal["confirm"] | Permit


@dataclass(frozen=True)
class Applied:
    """A definite result, with the provider's own reference if it gives one."""

    result: Any = None
    provider_ref: str | None = None


def _is_sqlalchemy_url(path: str | os.PathLike[str] | None) -> bool:
    """A URL the native stores do not open themselves."""
    if not isinstance(path, str) or "://" not in path:
        return False
    return path.split("://", 1)[0] not in ("postgres", "postgresql")


class ActionStore:
    """Where actions are recorded, and the public keys that may sign decisions.

    ``path`` is a SQLite file that survives restarts, or a ``postgres://`` URL for a
    PostgreSQL database shared by every runtime of the app (TLS is required and verified
    unless the URL says ``sslmode=disable``; ``sslrootcert=<path>`` adds a CA bundle). Any
    other URL (``mysql+pymysql://...``) opens a :class:`semafore.stores.SqlAlchemyBackend`;
    ``backend=`` takes your own :class:`semafore.stores.StoreBackend` instead of a path.
    ``decision_keys`` is ``kid=<base64url public key>[,...]`` and defaults to
    ``$SEMAFORE_DECISION_KEYS``; without keys, ``"confirm"`` actions are proposed but never run.
    ``tenant`` and ``app`` are bound into every proposal and must match what the backend signs.
    """

    def __init__(
        self,
        path: str | os.PathLike[str] | None,
        *,
        tenant: str,
        app: str,
        decision_keys: str | None = None,
        ttl: float = 300.0,
        reconciliation_owner: str = "customer",
        backend: Any = None,
    ) -> None:
        """Opens or creates the store; ``None`` keeps it in memory (tests only)."""
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        if backend is not None and path is not None:
            raise ValueError("give either a path or a backend, not both")
        if backend is None and _is_sqlalchemy_url(path):
            from .stores import SqlAlchemyBackend

            backend, path = SqlAlchemyBackend(os.fspath(path)), None  # type: ignore[arg-type]
        keys = decision_keys if decision_keys is not None else os.environ.get(DECISION_KEYS_ENV, "")
        self.tenant = tenant
        self.app = app
        self._native = _native.ActionStore(
            None if path is None else os.fspath(path),
            keys,
            tenant,
            app,
            int(ttl * 1000),
            reconciliation_owner,
            backend,
        )

    @classmethod
    def in_memory(cls, *, tenant: str = "dev", app: str = "dev", **kw: Any) -> ActionStore:
        """A store that forgets everything on exit, for tests."""
        return cls(None, tenant=tenant, app=app, **kw)

    @property
    def has_decision_keys(self) -> bool:
        """Whether any decision key is configured."""
        return bool(self._native.has_decision_keys)


if TYPE_CHECKING:
    from .agent import Context as _ContextBase
else:
    _ContextBase = object


class ActionContext:
    """What an executor sees: the immutable request, plus the session's context."""

    def __init__(self, ctx: _ContextBase, request: dict[str, Any]) -> None:
        """Wraps one effect request."""
        self.ctx = ctx
        self.action_id: str = request["action_id"]
        self.tenant: str = request["tenant"]
        self.schema_version: int = request["schema_version"]
        self.effect_key: str = request["effect_key"]
        self.attempt: int = request["attempt"]


Executor = Callable[..., Awaitable[Any]]
Readback = Callable[[ActionContext], Awaitable[Any]]


class Action:
    """A registered action. Use :meth:`readback` to register its authoritative read."""

    def __init__(
        self,
        fn: Executor,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any],
        policy: Policy,
        depends_on: Iterable[str],
        idempotency_window: float | None,
        schema_version: int,
    ) -> None:
        """Use :meth:`semafore.Agent.action` instead."""
        if not inspect.iscoroutinefunction(fn):
            raise TypeError("action executors must be async functions")
        if policy != "confirm" and not isinstance(policy, Permit):
            raise TypeError('policy is "confirm" or sf.actions.Permit(...)')
        if idempotency_window is not None and idempotency_window <= 0:
            raise ValueError("idempotency_window must be positive")
        if schema_version < 1:
            raise ValueError("schema_version starts at 1")
        self.fn = fn
        self.name = name
        self.description = description
        self.parameters = {**parameters, "additionalProperties": False}
        self.policy = policy
        self.depends_on = tuple(depends_on)
        self.idempotency_window = idempotency_window
        self.schema_version = schema_version
        self._readback: Readback | None = None

    def __call__(self, *args: Any, **kwargs: Any) -> Awaitable[Any]:
        """Calls the executor directly (for tests); the runtime never does this unclaimed."""
        return self.fn(*args, **kwargs)

    def readback(self, fn: Readback) -> Readback:
        """Registers ``async def (ctx) -> Applied | value | None``.

        It reads the provider's record for ``ctx.effect_key``: return the result if the
        effect exists, ``None`` if the provider says authoritatively that it does not, and
        raise :class:`OutcomeUnknown` if it cannot say.
        """
        if not inspect.iscoroutinefunction(fn):
            raise TypeError("readback must be an async function")
        self._readback = fn
        return fn

    def spec(self) -> dict[str, Any]:
        """The JSON the native runtime reads."""
        policy: dict[str, Any] = (
            {"kind": "confirm"}
            if self.policy == "confirm"
            else {"kind": "permit", "policy_version": self.policy.policy_version}
        )
        window = self.idempotency_window
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "schema_version": self.schema_version,
            "policy": policy,
            "depends_on": list(self.depends_on),
            "idempotency_window_ms": None if window is None else max(1, int(window * 1000)),
        }

    async def execute(self, ctx: ActionContext, arguments: dict[str, Any]) -> dict[str, Any]:
        """Runs the executor and returns the outcome JSON; never raises for provider errors."""
        try:
            out = await self.fn(ctx, **arguments)
        except ActionRejected as e:
            return {"kind": "rejected", "reason": str(e) or "rejected"}
        except OutcomeUnknown as e:
            return {"kind": "unknown", "reason": str(e) or "outcome unknown"}
        except Exception as e:
            return {"kind": "unknown", "reason": f"{type(e).__name__}: {e}"}
        return {"kind": "succeeded", **_applied(out)}

    async def read_back(self, ctx: ActionContext) -> dict[str, Any]:
        """Runs the readback and returns its JSON; unavailable if there is none or it fails."""
        if self._readback is None:
            return {"kind": "unavailable"}
        try:
            out = await self._readback(ctx)
        except Exception:
            return {"kind": "unavailable"}
        if out is None:
            return {"kind": "absent"}
        return {"kind": "found", **_applied(out)}


def _applied(out: Any) -> dict[str, Any]:
    if isinstance(out, Applied):
        return {"result": _jsonable(out.result), "provider_ref": out.provider_ref}
    return {"result": _jsonable(out), "provider_ref": None}


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def register(
    agent: Agent,
    fn: Executor,
    *,
    name: str | None,
    description: str | None,
    policy: Policy,
    depends_on: Iterable[str],
    idempotency_window: float | None,
    schema_version: int,
) -> Action:
    """Builds an :class:`Action` from ``fn``'s signature (its first parameter is the context)."""
    from ._schema import parameters_schema

    action = Action(
        fn,
        name=name or fn.__name__,
        description=description or inspect.getdoc(fn) or "",
        parameters=parameters_schema(fn, 1),
        policy=policy,
        depends_on=depends_on,
        idempotency_window=idempotency_window,
        schema_version=schema_version,
    )
    if action.name in agent._tools or action.name in agent._actions:
        raise ValueError(f"{action.name!r} is already registered")
    agent._actions[action.name] = action
    return action


# ---- backend helpers -----------------------------------------------------------------------


def generate_key() -> bytes:
    """A new 32-byte Ed25519 secret key. Keep it in your backend's secret store."""
    return secrets.token_bytes(32)


def public_key(secret_key: bytes) -> str:
    """The base64url public key for ``$SEMAFORE_DECISION_KEYS`` (``kid=<this>``)."""
    return str(_native.decision_public_key(secret_key))


def digest(arguments: Any) -> str:
    """The ``sha256:<hex>`` digest of canonical JSON, as ``action.proposed`` carries it."""
    return str(_native.action_digest(json.dumps(arguments)))


def sign_decision(
    secret_key: bytes,
    key_id: str,
    *,
    proposal_id: str,
    digest: str,
    principal: str,
    tenant: str,
    app: str,
    revision: str,
    policy_version: str,
    approve: bool,
    expires_at_ms: int,
    decision_id: str | None = None,
) -> str:
    """Signs a decision on one proposal, for the client to relay with ``action.decide``.

    Bind it to exactly what your user saw: the proposal ID and the argument digest from
    ``action.proposed``. The runtime refuses a token for another digest, scope or session,
    an expired one, and any second use of the same decision.
    """
    decision = {
        "decision_id": decision_id or f"dec_{uuid.uuid4().hex}",
        "proposal_id": proposal_id,
        "digest": digest,
        "principal": principal,
        "tenant": tenant,
        "app": app,
        "revision": revision,
        "policy_version": policy_version,
        "verdict": "approve" if approve else "reject",
        "expires_at_ms": expires_at_ms,
    }
    return str(_native.sign_decision(json.dumps(decision), key_id, secret_key))


def key_config(key_id: str, secret_key: bytes) -> str:
    """``kid=<public key>``, one entry of ``$SEMAFORE_DECISION_KEYS``."""
    return f"{key_id}={public_key(secret_key)}"
