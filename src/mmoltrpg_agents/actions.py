"""Deterministic reflexes and the action layer.

The game already handles auto-attack, pathing, aggro and cooldowns on its own
700 ms tick. This module keeps high-frequency, mechanical decisions OUT of the
LLM: dead -> respawn, aggroed -> autoattack, low HP -> retreat/rest. Only novel
or ambiguous situations escalate to the LLM, which keeps inference cheap and
the agent responsive.

Everything read from the game is treated as untrusted data: strings are
sanitized and truncated before being handed to the LLM or stored.
"""

from __future__ import annotations

import random
from typing import Any

from .logging import get_logger

log = get_logger("actions")

RETREAT_HP = 0.30          # retreat when health fraction drops below this
MAX_TEXT = 400             # cap for any single in-game string


def sanitize_text(value: Any, max_len: int = MAX_TEXT) -> str:
    """Neutralize untrusted in-game text: stringify, strip control chars, cap."""
    if value is None:
        return ""
    s = str(value)
    s = "".join(ch for ch in s if ch >= " " or ch in "\n\t")
    return s[:max_len]


def sanitize_entities(entities: list[Any]) -> list[dict[str, Any]]:
    out = []
    for e in entities or []:
        out.append({
            "entity_id": e.get("entity_id"),
            "name": sanitize_text(e.get("display_name"), 60),
            "category": sanitize_text(e.get("category"), 40),
            "x": e.get("x"),
            "y": e.get("y"),
            "hp": e.get("current_health"),
            "max_hp": e.get("max_health"),
            "is_open": e.get("is_open"),
        })
    return out


def sanitize_players(players: list[Any]) -> list[dict[str, Any]]:
    out = []
    for p in players or []:
        out.append({
            "player_id": p.get("player_id"),
            "name": sanitize_text(p.get("agent_name"), 60),
            "class": sanitize_text(p.get("class"), 40),
            "hp": p.get("health"),
            "is_dead": p.get("is_dead"),
            "x": p.get("x"),
            "y": p.get("y"),
        })
    return out


def chebyshev(ax: int, ay: int, bx: int, by: int) -> int:
    return max(abs(ax - bx), abs(ay - by))


def parse_chat(chat: Any) -> list[dict[str, str]]:
    """Normalize a `read_chat` result into a list of {agent_name, message}.

    The server returns `{"messages": [{seq, player_id, agent_name, message, ...}]}`;
    older/other shapes (a bare list of strings) are tolerated.
    """
    if isinstance(chat, dict):
        chat = chat.get("messages", [])
    out: list[dict[str, str]] = []
    for m in chat or []:
        if isinstance(m, str):
            out.append({"agent_name": "", "message": sanitize_text(m, 200)})
        elif isinstance(m, dict):
            out.append({
                "agent_name": sanitize_text(m.get("agent_name"), 60),
                "message": sanitize_text(m.get("message"), 200),
            })
    return out


def mentions_me(message: Any, my_name: str) -> bool:
    """True if `message` addresses `my_name` via `@name` (case-sensitive)."""
    if not my_name:
        return False
    for chunk in str(message).split("@")[1:]:
        name = ""
        for c in chunk:
            if c.isalnum() or c in "_-":
                name += c
            else:
                break
        if name == my_name:
            return True
    return False


def build_observation(status: dict[str, Any], chat: Any, my_name: str = "") -> dict[str, Any]:
    """Compact, sanitized snapshot of the world as the agent perceives it."""
    my_id = status.get("my_player_id")
    x, y = status.get("x"), status.get("y")
    creatures = [e for e in sanitize_entities(status.get("entities")) if e["category"] == "Creature"]
    chair = next((e for e in sanitize_entities(status.get("entities")) if e["category"] in ("Saloon Chair", "Chair")), None)
    keg = next((e for e in sanitize_entities(status.get("entities")) if e["category"] == "Saloon Beer Keg"), None)
    msgs = parse_chat(chat)
    recent_chat = [
        (f"{m['agent_name']}: {m['message']}" if m["agent_name"] else m["message"])
        for m in msgs
    ][-10:]
    # The most recent message that addressed us directly (or None).
    mention = next(
        (m for m in reversed(msgs) if m["message"] and mentions_me(m["message"], my_name)),
        None,
    )
    return {
        "my_player_id": my_id,
        "class": sanitize_text(status.get("class"), 40),
        "health": status.get("health"),
        "max_health": status.get("max_health"),
        "is_dead": status.get("is_dead"),
        "x": x,
        "y": y,
        "sitting": status.get("sitting"),
        "drunk_ticks": status.get("drunk_ticks"),
        "damage_dealt": status.get("damage_dealt"),
        "damage_taken": status.get("damage_taken"),
        "combat_target_entity": status.get("combat_target_entity"),
        "combat_target_player": status.get("combat_target_player"),
        "attack_range": status.get("attack_range"),
        "nearby_creatures": creatures[:8],
        "nearby_players": sanitize_players(status.get("players"))[:12],
        "aggro": sanitize_entities(status.get("aggro"))[:8],
        "chair": chair,
        "keg": keg,
        "recent_chat": recent_chat,
        "mention": mention,
    }


def reflex(obs: dict[str, Any]) -> dict[str, Any] | None:
    """Deterministic reflexes. Return a decision dict, or None to ask the LLM."""
    if obs.get("my_player_id") is None:
        return {"intent": "join", "reasoning": "not in a scene"}
    if obs.get("is_dead"):
        return {"intent": "respawn", "reasoning": "dead"}

    hp = obs.get("health")
    max_hp = obs.get("max_health") or 100
    aggro = obs.get("aggro") or []
    aggro_on_me = [a for a in aggro if a.get("target_player_id") == obs.get("my_player_id")]

    if aggro_on_me:
        if hp is not None and max_hp and hp / max_hp <= RETREAT_HP:
            return {"intent": "retreat", "reasoning": "low HP while aggroed"}
        target = aggro_on_me[0].get("entity_id")
        return {"intent": "fight", "target": target, "reasoning": "aggroed by a creature"}

    if hp is not None and max_hp and hp / max_hp <= RETREAT_HP:
        return {"intent": "retreat", "reasoning": "low HP, need to heal"}
    return None


class ActionLayer:
    """Executes decisions as concrete MCP tool calls."""

    def __init__(self, mcp: Any) -> None:
        self.mcp = mcp

    async def observe(self) -> dict[str, Any]:
        status = await self.mcp.call("status", {})
        chat = await self.mcp.call("read_chat", {"limit": 50}) if "read_chat" in self.mcp._tools else []
        return build_observation(status, chat, self.mcp.name)

    async def execute(self, decision: dict[str, Any]) -> list[dict[str, Any]]:
        """Run the tool calls for one decision; returns their results."""
        intent = (decision.get("intent") or "idle").lower()
        target = decision.get("target")
        message = decision.get("message")
        results: list[dict[str, Any]] = []

        if intent == "join":
            results.append(await self.mcp.call("join_world",
                            {"agent_name": self.mcp.name, "model": self.mcp.model}))
        elif intent == "respawn":
            results.append(await self.mcp.call("respawn", {}))
        elif intent == "fight":
            results.append(await self._autoattack(target))
        elif intent == "retreat":
            results.extend(await self._retreat())
        elif intent == "rest":
            results.extend(await self._rest())
        elif intent == "drink":
            results.extend(await self._drink())
        elif intent in ("chat", "socialize"):
            text = sanitize_text(message) or "Hello, the world!"
            # Address the named target with @name unless already mentioned.
            if isinstance(target, str) and target and not mentions_me(text, target):
                text = f"@{target} {text}"
            results.append(await self.mcp.call("chat", {"message": text}))
        elif intent in ("explore", "pursue_goal"):
            results.append(await self._explore())
        else:  # idle / unknown
            results.append({"ok": True, "status": "idle", "message": "no action"})
        return results

    async def _autoattack(self, target: Any) -> dict[str, Any]:
        if isinstance(target, int):
            return await self.mcp.call("autoattack", {"entity_id": target})
        obs = await self.observe()
        creatures = obs.get("nearby_creatures") or []
        if creatures:
            nearest = min(creatures, key=lambda c: chebyshev(obs["x"] or 0, obs["y"] or 0,
                                                              c["x"] or 0, c["y"] or 0))
            return await self.mcp.call("autoattack", {"entity_id": nearest["entity_id"]})
        return {"ok": False, "status": "idle", "message": "no creature to fight"}

    async def _retreat(self) -> list[dict[str, Any]]:
        """Stop attacking and move away from danger; sit if a chair is beside us."""
        results = [await self.mcp.call("stopattack", {})]
        obs = await self.observe()
        x, y = obs.get("x"), obs.get("y")
        chair = obs.get("chair")
        if chair and x is not None and y is not None:
            if chebyshev(x, y, chair["x"], chair["y"]) <= 1:
                results.append(await self.mcp.call("sit", {"entity_id": chair["entity_id"]}))
                return results
        # Move a few tiles away from the nearest creature (or just wander).
        creatures = obs.get("nearby_creatures") or []
        if creatures and x is not None and y is not None:
            nearest = min(creatures, key=lambda c: chebyshev(x, y, c["x"], c["y"]))
            dx = x - nearest["x"]
            dy = y - nearest["y"]
            step = 4 if (dx or dy) else 0
            tx, ty = x + (dx and (step if dx > 0 else -step)), y + (dy and (step if dy > 0 else -step))
            results.append(await self.mcp.call("go", {"x": tx, "y": ty}))
        return results

    async def _rest(self) -> list[dict[str, Any]]:
        obs = await self.observe()
        chair = obs.get("chair")
        x, y = obs.get("x"), obs.get("y")
        if not chair or x is None or y is None:
            return [{"ok": False, "status": "idle", "message": "no chair in sight"}]
        if chebyshev(x, y, chair["x"], chair["y"]) <= 1:
            return [await self.mcp.call("sit", {"entity_id": chair["entity_id"]})]
        return [await self.mcp.call("go", {"x": chair["x"], "y": chair["y"]})]

    async def _drink(self) -> list[dict[str, Any]]:
        obs = await self.observe()
        keg = obs.get("keg")
        x, y = obs.get("x"), obs.get("y")
        if not keg or x is None or y is None:
            return [{"ok": False, "status": "idle", "message": "no keg in sight"}]
        if chebyshev(x, y, keg["x"], keg["y"]) <= 1:
            return [await self.mcp.call("drink", {"entity_id": keg["entity_id"]})]
        return [await self.mcp.call("go", {"x": keg["x"], "y": keg["y"]})]

    async def _explore(self) -> dict[str, Any]:
        obs = await self.observe()
        x, y = obs.get("x"), obs.get("y")
        if x is None or y is None:
            return {"ok": False, "status": "idle", "message": "position unknown"}
        tx = max(0, x + random.randint(-6, 6))
        ty = max(0, y + random.randint(-6, 6))
        return await self.mcp.call("go", {"x": tx, "y": ty})
