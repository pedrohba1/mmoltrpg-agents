"""Focused tests for the reconnect fix: `call()` must raise `ReconnectFailed`
within a bounded time instead of hanging forever on a dropped session, and
`connect()` must be bounded by its total timeout."""

import asyncio

import pytest

from mmoltrpg_agents import mcp_client as mc
from mmoltrpg_agents.mcp_client import MCPClient, ReconnectFailed


def _patch_sleep(monkeypatch):
    """Remove backoff sleeps so the retry loop runs at test speed."""
    async def no_sleep(*_args, **_kwargs):
        return None

    monkeypatch.setattr(mc.asyncio, "sleep", no_sleep)


def _fail_connect(monkeypatch):
    """Fake `connect()` to fail fast so the test exercises the retry loop,
    not real networking."""
    async def fake_connect(self):
        raise ConnectionError("reconnect failed")

    monkeypatch.setattr(MCPClient, "connect", fake_connect)


class _RaisingSession:
    def __init__(self):
        self.calls = 0

    async def call_tool(self, tool, args):
        self.calls += 1
        raise ConnectionError("session dropped")


async def test_call_raises_reconnect_failed_on_dropped_session(monkeypatch):
    """A dropped session (call_tool raises) reaches MAX_RETRIES and surfaces
    as ReconnectFailed instead of hanging forever."""
    _patch_sleep(monkeypatch)
    _fail_connect(monkeypatch)
    mcp = MCPClient(endpoint="http://test")
    session = _RaisingSession()
    mcp._session = session

    with pytest.raises(ReconnectFailed):
        await mcp.call("status", {})

    # The original session is used once, then closed and replaced; the retry
    # loop drives the remaining attempts through the (faked) connect().
    assert session.calls == 1


class _HangingSession:
    async def call_tool(self, tool, args):
        await asyncio.Future()  # never completes: a wedged SSE stream


async def test_call_bounds_a_hung_call_tool(monkeypatch):
    """A wedged call_tool that never returns is bounded by the call timeout and
    still surfaces as ReconnectFailed rather than blocking the loop forever."""
    _patch_sleep(monkeypatch)
    _fail_connect(monkeypatch)
    monkeypatch.setattr(mc, "_CALL_TIMEOUT", 0.05)
    mcp = MCPClient(endpoint="http://test")
    mcp._session = _HangingSession()

    with pytest.raises(ReconnectFailed):
        await asyncio.wait_for(mcp.call("status", {}), timeout=2.0)


async def test_connect_is_bounded_by_total_timeout(monkeypatch):
    """A hung _open() cannot hang connect() forever: it is capped by the
    total-connect timeout."""
    monkeypatch.setattr(mc, "_CONNECT_TOTAL_TIMEOUT", 0.05)

    async def hang_open(self):
        await asyncio.Future()  # never completes

    monkeypatch.setattr(MCPClient, "_open", hang_open)
    mcp = MCPClient(endpoint="http://test")

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(mcp.connect(), timeout=2.0)
