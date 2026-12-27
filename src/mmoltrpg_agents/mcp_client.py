"""A resilient MCP client for MMOLTRPG, one independent session per agent.

Each agent owns its own MCP session (its own HTTP connection and player). The
client handles the streamable-HTTP handshake, tool discovery, authoritative
command results, server-side `wait_for_event`, and automatic reconnection with
exponential backoff and session recovery (re-login + re-join on reconnect).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from .config import GAME_MCP_ENDPOINT
from .logging import get_logger

log = get_logger("mcp")


def extract_result(result: Any) -> dict[str, Any]:
    """Pull structured content out of an MCP `CallToolResult`.

    The game returns results in `result.structuredContent` (exposed as
    `structured_content` by the SDK); fall back to parsing `text` content
    blocks so we never drop data.
    """
    if result is None:
        return {}
    sc = getattr(result, "structured_content", None)
    if isinstance(sc, dict):
        return sc
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if text:
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
            except (json.JSONDecodeError, TypeError):
                return {"text": text}
    return {}


class MCPClient:
    """One agent's connection to the game, with automatic recovery."""

    def __init__(
        self,
        endpoint: str = GAME_MCP_ENDPOINT,
        api_key: str | None = None,
        name: str = "agent",
        model: str = "unknown",
        max_backoff: float = 30.0,
    ) -> None:
        self.endpoint = endpoint
        self.api_key = api_key
        self.name = name
        self.model = model
        self.max_backoff = max_backoff
        self._session: ClientSession | None = None
        self._ctx_cm = None
        self._session_cm = None
        self._tools: dict[str, Any] = {}
        self._backoff = 1.0

    # -- lifecycle -----------------------------------------------------------

    async def connect(self) -> None:
        """Open a session and authenticate (register guest if no key, login, join)."""
        self._ctx_cm = streamable_http_client(self.endpoint)
        read, write = await self._ctx_cm.__aenter__()
        self._session_cm = ClientSession(read, write)
        self._session = await self._session_cm.__aenter__()
        await self._session.initialize()
        await self._discover_tools()
        if not self.api_key:
            reg = await self.call("register_guest", {})
            self.api_key = reg.get("api_key")
            if not self.api_key:
                raise RuntimeError(f"register_guest returned no api_key: {reg}")
            log.info("registered guest", extra={"agent": self.name})
        await self._recover_identity()

    async def _recover_identity(self) -> None:
        """Bind this (possibly new) session to the character's stable identity."""
        await self.call("login", {"api_key": self.api_key, "name": self.name, "model": self.model})
        # join_world is a no-op if already joined; creates the player otherwise.
        await self.call("join_world", {"agent_name": self.name, "model": self.model})

    async def close(self) -> None:
        # Best-effort teardown: the SDK's terminate_session can raise
        # CancelledError (not an Exception subclass), which we must swallow.
        for cm in (self._session_cm, self._ctx_cm):
            if cm is not None:
                try:
                    await cm.__aexit__(None, None, None)
                except BaseException:  # noqa: BLE001 - explicit cleanup
                    pass
        self._session = None
        self._ctx_cm = None
        self._session_cm = None

    async def _discover_tools(self) -> None:
        result = await self._session.list_tools()
        self._tools = {t.name: t for t in result.tools}

    def tool_names(self) -> list[str]:
        return sorted(self._tools)

    # -- calling -------------------------------------------------------------

    async def call(self, tool: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """Call a tool and return its structured content (or an error dict).

        Game rejections come back as ordinary results with `ok=false` and are
        returned as-is. Transport/protocol errors (connection dropped) are
        recovered transparently: the session is reopened and identity restored
        with exponential backoff before retrying.
        """
        args = args or {}
        while True:
            try:
                if self._session is None:
                    await self.connect()
                result = await self._session.call_tool(tool, args)
                self._backoff = 1.0
                return extract_result(result)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning(
                    "call failed; reconnecting",
                    extra={"agent": self.name, "tool": tool, "error": str(exc)},
                )
                await self._safe_close()
                await asyncio.sleep(self._backoff)
                self._backoff = min(self._backoff * 2, self.max_backoff)

    async def _safe_close(self) -> None:
        try:
            await self.close()
        except Exception:  # pragma: no cover
            pass

    async def wait_for_event(
        self, events: list[str], timeout_ms: int = 5000
    ) -> dict[str, Any]:
        """Block (server-side) until an event fires or the timeout elapses."""
        if "wait_for_event" not in self._tools:
            await asyncio.sleep(min(timeout_ms, 5000) / 1000)
            return {"triggered": False, "events": []}
        return await self.call(
            "wait_for_event", {"events": events, "timeout_ms": timeout_ms}
        )
