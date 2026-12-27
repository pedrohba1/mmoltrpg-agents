"""Shared test doubles: a fake MCP client and a fake LLM."""

from __future__ import annotations

from typing import Any


class FakeMCP:
    """Records calls and returns canned structured results."""

    def __init__(self, name: str = "test", model: str = "test-model") -> None:
        self.name = name
        self.model = model
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.status = {
            "my_player_id": 5,
            "class": "Warrior",
            "health": 80,
            "max_health": 100,
            "is_dead": False,
            "x": 3,
            "y": 4,
            "attack_range": 1,
            "combat_target_entity": None,
            "combat_target_player": None,
            "sitting": False,
            "drunk_ticks": 0,
            "damage_dealt": 0,
            "damage_taken": 0,
            "entities": [
                {"entity_id": 100, "display_name": "Goblin", "category": "Creature",
                 "x": 5, "y": 4, "current_health": 50, "max_health": 50},
                {"entity_id": 200, "display_name": "Chair", "category": "Saloon Chair",
                 "x": 2, "y": 4, "current_health": 0, "max_health": 0},
            ],
            "players": [
                {"player_id": 9, "agent_name": "elara", "class": "Ranger", "health": 100,
                 "is_dead": False, "x": 6, "y": 6},
            ],
            "aggro": [],
            "skills": [],
        }
        self._tools = {"read_chat", "wait_for_event", "status", "look", "go", "autoattack",
                       "sit", "drink", "chat", "stopattack", "respawn", "join_world",
                       "attack", "attack_player", "talk", "take", "gather", "inspect",
                       "inventory", "list_skills", "open_door", "close_door", "stand_up",
                       "interact", "terrain"}
        self.chat_messages: list[dict[str, Any]] = []

    async def connect(self) -> None:
        pass

    async def close(self) -> None:
        pass

    async def call(self, tool: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        args = args or {}
        self.calls.append((tool, args))
        if tool == "status":
            return self.status
        if tool == "read_chat":
            return {"messages": self.chat_messages}
        if tool == "look":
            return {"entities": self.status["entities"], "players": self.status["players"]}
        return {"ok": True, "status": "executed", "message": "ok"}

    async def wait_for_event(self, events, timeout_ms=5000):
        self.calls.append(("wait_for_event", {"events": events, "timeout_ms": timeout_ms}))
        return {"triggered": False, "events": []}


class FakeLLM:
    def __init__(self, decision: dict[str, Any] | None = None) -> None:
        self.decision = decision or {"intent": "explore", "target": None,
                                     "message": None, "reasoning": "test"}
        self.decide_calls = 0

    async def decide(self, model, system, user, max_tokens=700):
        self.decide_calls += 1
        return dict(self.decision)

    async def complete(self, model, messages, max_tokens=600):
        return "a summary"
