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

from .config import GAME_MCP_ENDPOINT, WORLD_SCENE
from .logging import get_logger

log = get_logger("mcp")

_CONNECT_TIMEOUT = 10.0        # hard cap per connect step (never hang forever)
_CONNECT_TOTAL_TIMEOUT = 30.0  # whole connect() must finish or raise by then
_CALL_TIMEOUT = 30.0           # hard cap on a single tool call
_CLOSE_TIMEOUT = 5.0           # hard cap on session teardown
MAX_RETRIES = 3                # consecutive reconnect attempts before giving up


class ReconnectFailed(Exception):
    """Raised when a call cannot recover after repeated reconnect attempts."""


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
        char_class: str = "Wizzard",
        max_backoff: float = 30.0,
    ) -> None:
        self.endpoint = endpoint
        self.api_key = api_key
        self.name = name
        self.model = model
        self.char_class = char_class
        self.max_backoff = max_backoff
        self._session: ClientSession | None = None
        self._ctx_cm = None
        self._session_cm = None
        self._tools: dict[str, Any] = {}
        self._backoff = 1.0

    # -- lifecycle -----------------------------------------------------------

    async def connect(self) -> None:
        """Open a session and authenticate (register guest if no key, login, join).

        Single-shot: setup steps use `_call_once` (no reconnect recursion), so a
        failure raises after cleaning up, and the caller (supervisor `_connect`
        or `call`'s retry) re-invokes `connect` with backoff.
        """
        await asyncio.wait_for(self._open(), timeout=_CONNECT_TOTAL_TIMEOUT)

    async def _open(self) -> None:
        """Open and authenticate one session; single-shot, no reconnect recursion."""
        await self.close()  # clear any half-open state from a prior attempt
        self._ctx_cm = streamable_http_client(self.endpoint)
        read, write = await asyncio.wait_for(
            self._ctx_cm.__aenter__(), timeout=_CONNECT_TIMEOUT,
        )
        self._session_cm = ClientSession(read, write)
        self._session = await asyncio.wait_for(
            self._session_cm.__aenter__(), timeout=_CONNECT_TIMEOUT,
        )
        try:
            await asyncio.wait_for(self._session.initialize(), timeout=_CONNECT_TIMEOUT)
            await asyncio.wait_for(self._discover_tools(), timeout=_CONNECT_TIMEOUT)
            if not self.api_key:
                reg = await asyncio.wait_for(self._call_once("register_guest", {}), timeout=_CONNECT_TIMEOUT)
                self.api_key = reg.get("api_key")
                if not self.api_key:
                    raise RuntimeError(f"register_guest returned no api_key: {reg}")
                log.info("registered guest", extra={"agent": self.name})
            await asyncio.wait_for(self._recover_identity(), timeout=_CONNECT_TIMEOUT)
        except BaseException:
            await self.close()
            raise

    async def _recover_identity(self) -> None:
        """Bind this (possibly new) session to the character's stable identity."""
        await self._call_once("login", {"api_key": self.api_key, "name": self.name, "model": self.model})
        # Enter the world as the agent's configured class. join_world defaults
        # to Wizzard; join_as_class lets a Warrior/Ranger keep their role.
        await self._call_once(
            "join_as_class",
            {"scene_id": WORLD_SCENE, "class": self.char_class,
             "agent_name": self.name, "model": self.model},
        )

    async def close(self) -> None:
        # Best-effort teardown with a hard timeout so a wedged session can't
        # hang us forever. terminate_session may raise CancelledError (not an
        # Exception subclass), which we swallow.
        for cm in (self._session_cm, self._ctx_cm):
            if cm is not None:
                try:
                    await asyncio.wait_for(
                        cm.__aexit__(None, None, None), timeout=_CLOSE_TIMEOUT,
                    )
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

    async def _call_once(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        """A single tool call with no reconnect logic (used during setup)."""
        result = await self._session.call_tool(tool, args)
        return extract_result(result)

    async def call(self, tool: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """Call a tool and return its structured content (or an error dict).

        Game rejections come back as ordinary results with `ok=false` and are
        returned as-is. Transport/protocol errors (connection dropped) are
        recovered transparently: the session is reopened and identity restored
        with exponential backoff before retrying.
        """
        args = args or {}
        attempts = 0
        while True:
            try:
                if self._session is None:
                    await self.connect()
                result = await asyncio.wait_for(
                    self._session.call_tool(tool, args), timeout=_CALL_TIMEOUT,
                )
                self._backoff = 1.0
                return extract_result(result)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                attempts += 1
                if attempts >= MAX_RETRIES:
                    raise ReconnectFailed(
                        f"{self.name}: {tool} failed after {attempts} attempts: {exc}"
                    ) from exc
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
