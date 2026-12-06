"""Shared plumbing for the HTTP providers: the optional ``httpx`` import, keys and errors."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import httpx

# Connecting is bounded; reading is not, since speech streams for as long as the text lasts.
CONNECT_TIMEOUT_S = 10.0


def httpx_module() -> Any:
    """``httpx``, or a clear error naming the extra to install."""
    try:
        import httpx
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("this provider needs httpx: pip install 'semafore[providers]'") from e
    return httpx


def api_key(env: str) -> str:
    """The key in ``env``; raises naming the variable (never the value) when it is unset."""
    key = os.environ.get(env, "")
    if not key:
        raise RuntimeError(f"set {env} to use this provider")
    return key


def client(base_url: str) -> httpx.AsyncClient:
    """An async client for one provider."""
    httpx = httpx_module()
    return httpx.AsyncClient(
        base_url=base_url, timeout=httpx.Timeout(None, connect=CONNECT_TIMEOUT_S)
    )


class ProviderHTTPError(RuntimeError):
    """A provider answered with an error status.

    The message (logged on the server) holds the start of the body; clients are told only
    :attr:`client_message`, as the Rust providers do.
    """

    def __init__(self, provider: str, status: int, body: str) -> None:
        """Records the status and the start of the body; never the request or its key."""
        super().__init__(f"{provider} returned HTTP {status}: {body}")
        self.status = status
        self.client_message = f"{provider} returned HTTP {status}"


async def raise_for_status(response: httpx.Response, provider: str) -> None:
    """Raises :class:`ProviderHTTPError` unless the response succeeded."""
    if response.is_success:
        return
    body = (await response.aread())[:300].decode("utf-8", "replace")
    raise ProviderHTTPError(provider, response.status_code, body)
