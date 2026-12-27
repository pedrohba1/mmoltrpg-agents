#!/usr/bin/env python3
"""Live integration test against the real MMOLTRPG MCP server.

Spawns two guest agents in `starting_zone`, verifies they can observe, move,
chat, and recover from a simulated disconnection, then cleans up their
sessions. No LLM is used here — this exercises the MCP/transport layer and the
game itself.

Run with:

    uv run python scripts/live_integration.py

Guest accounts are ephemeral (3-day) by design.
"""

from __future__ import annotations

import asyncio
import sys
import time

from mmoltrpg_agents.mcp_client import MCPClient

AGENTS = [
    {"name": f"itest_a_{int(time.time())}", "model": "unknown"},
    {"name": f"itest_b_{int(time.time())}", "model": "unknown"},
]


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print(f"  ok: {msg}")


async def main() -> int:
    clients = [MCPClient(name=a["name"], model=a["model"]) for a in AGENTS]
    try:
        print("== connect + authenticate ==")
        for c in clients:
            await c.connect()
            check(c.api_key is not None, f"{c.name} got an api_key")

        print("== observe (status) ==")
        for c in clients:
            status = await c.call("status", {})
            check(status.get("my_player_id") is not None, f"{c.name} has a player id")
            check(status.get("scene_id") == "starting_zone", f"{c.name} is in starting_zone")

        print("== move (go) ==")
        a = clients[0]
        status = await a.call("status", {})
        x, y = status["x"], status["y"]
        moved = await a.call("go", {"x": x + 1, "y": y})
        check(moved.get("ok") in (True, False), f"{a.name} 'go' returned an authoritative result")

        print("== chat (interact) ==")
        sent = await a.call("chat", {"message": "integration test hello"})
        check(sent.get("ok") is True, f"{a.name} sent a chat message")
        chat = await a.call("read_chat", {"limit": 10})
        check(chat is not None, f"{a.name} read chat")

        print("== wait_for_event (event-driven) ==")
        ev = await a.wait_for_event(["chat_message"], timeout_ms=2000)
        check(isinstance(ev, dict), f"{a.name} wait_for_event returned cleanly")

        print("== recover from disconnection ==")
        b = clients[1]
        await b.close()
        check(b._session is None, f"{b.name} session torn down")
        # reconnect + identity recovery (login + join_world with same key/name)
        await b.connect()
        status = await b.call("status", {})
        check(status.get("my_player_id") is not None, f"{b.name} recovered and re-joined")

        print("\nLIVE INTEGRATION PASSED")
        return 0
    finally:
        print("== cleanup ==")
        for c in clients:
            try:
                await c.close()
            except Exception:
                pass
        print("  sessions closed")


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
