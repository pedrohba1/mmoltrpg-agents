"""The LangGraph cognitive loop shared by every agent.

One graph definition, many independent instances. Each agent instance runs the
same nodes — Observe -> Recall -> Decide -> Execute -> Reflect -> Wait — over
its OWN MCP session, identity, memory namespace, and checkpoint thread. The
graph models exactly one cognitive cycle; the supervisor loops it (bounded
executions, continuous operation).

Deterministic reflexes (see `actions.reflex`) short-circuit `Decide` so the
LLM is only consulted for novel/ambiguous situations. Checkpointing via
LangGraph makes every cycle resumable across restarts.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .actions import ActionLayer, reflex, sanitize_text
from .config import AgentConfig, Settings
from .logging import get_logger
from .llm import LLMClient
from .memory import MemoryStore

log = get_logger("agent")

SUMMARY_THRESHOLD = 120   # memories before folding old ones into a summary
KEEP_MEMORIES = 60        # memories retained after summarization


class AgentState(TypedDict, total=False):
    cycle: int
    observation: dict[str, Any]
    memories: list[dict[str, Any]]
    relationships: dict[str, dict[str, Any]]
    summary: str
    decision: dict[str, Any]
    used_llm: bool
    results: list[dict[str, Any]]
    reflection: str


@asynccontextmanager
async def sqlite_checkpointer(path: str):
    """A per-agent SQLite checkpointer living in that agent's own DB file."""
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    async with AsyncSqliteSaver.from_conn_string(path) as saver:
        yield saver


@asynccontextmanager
async def postgres_checkpointer(settings: Settings):
    try:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "PostgreSQL support needs 'langgraph-checkpoint-postgres' and "
            "'psycopg[binary]'. Install with: uv sync --group postgres"
        ) from exc
    saver = AsyncPostgresSaver.from_conn_string(settings.database_url)
    await saver.setup()
    try:
        yield saver
    finally:
        await saver.aclose() if hasattr(saver, "aclose") else None


class Agent:
    def __init__(
        self,
        config: AgentConfig,
        settings: Settings,
        mcp: Any,
        llm: LLMClient,
        memory: MemoryStore,
        checkpointer: Any = None,
    ) -> None:
        self.config = config
        self.settings = settings
        self.mcp = mcp
        self.llm = llm
        self.memory = memory
        self.actions = ActionLayer(mcp)
        self.name = config.name
        self.cycle = 0
        # One shared checkpointer serves every agent (thread_id scopes state),
        # so we get a single DB connection instead of one per agent.
        self.graph = self._build_graph(checkpointer)

    def replace_mcp(self, mcp: Any) -> None:
        """Swap in a fresh MCP client (after a failed reconnect)."""
        self.mcp = mcp
        self.actions = ActionLayer(mcp)

    # -- graph construction --------------------------------------------------

    def _build_graph(self, checkpointer: Any):
        g = StateGraph(AgentState)
        g.add_node("observe", self._observe)
        g.add_node("recall", self._recall)
        g.add_node("decide", self._decide)
        g.add_node("execute", self._execute)
        g.add_node("reflect", self._reflect)
        g.add_node("wait", self._wait)
        g.add_edge(START, "observe")
        g.add_edge("observe", "recall")
        g.add_edge("recall", "decide")
        g.add_edge("decide", "execute")
        g.add_edge("execute", "reflect")
        g.add_edge("reflect", "wait")
        g.add_edge("wait", END)
        return g.compile(checkpointer=checkpointer)

    # -- nodes ---------------------------------------------------------------

    async def _observe(self, state: AgentState) -> dict[str, Any]:
        observation = await self.actions.observe()
        return {"observation": observation}

    async def _recall(self, state: AgentState) -> dict[str, Any]:
        memories = await self.memory.recall(self.name)
        relationships = await self.memory.relationships(self.name)
        summary = await self.memory.get_summary(self.name)
        return {"memories": memories, "relationships": relationships, "summary": summary}

    async def _decide(self, state: AgentState) -> dict[str, Any]:
        obs = state.get("observation", {})
        # Deterministic reflexes first — no LLM cost for mechanical reactions.
        decision = reflex(obs)
        if decision is not None:
            return {"decision": decision, "used_llm": False}

        mention = obs.get("mention")
        user = self._build_prompt(
            obs, state.get("memories", []), state.get("relationships", {}),
            state.get("summary", ""),
        )
        if mention:
            sender = mention.get("agent_name") or "someone"
            user += (
                f"\n\nIMPORTANT: you were just addressed directly by @{sender}, who wrote: "
                f"'{sanitize_text(mention.get('message'), 200)}'. "
                "Reply to them in chat (intent 'chat' or 'socialize'), addressing them with @their_name."
            )
        decision = await self.llm.decide(
            self.config.model, self.config.system_prompt(), user,
        )

        # Guarantee a response when addressed directly: if the model wandered
        # off to another intent, fall back to an acknowledgment aimed at them.
        if mention and decision.get("intent") not in ("chat", "socialize"):
            sender = mention.get("agent_name")
            decision = {
                "intent": "chat",
                "target": sender,
                "message": "Hello!",
                "reasoning": "respond to a direct mention",
            }
        return {"decision": decision, "used_llm": True}

    async def _execute(self, state: AgentState) -> dict[str, Any]:
        decision = state.get("decision", {"intent": "idle"})
        results = await self.actions.execute(decision)
        return {"results": results}

    async def _reflect(self, state: AgentState) -> dict[str, Any]:
        decision = state.get("decision", {})
        results = state.get("results", [])
        obs = state.get("observation", {})
        importance = 0.5
        if any(r.get("status") == "rejected" for r in results):
            importance = 0.9
        elif decision.get("intent") in ("chat", "socialize", "fight", "retreat"):
            importance = 0.7
        await self.memory.remember(
            self.name, "cycle",
            {"intent": decision.get("intent"), "reasoning": sanitize_text(decision.get("reasoning"), 300),
             "outcomes": [r.get("status") for r in results]},
            importance=importance,
        )
        await self._note_relationships(state)
        summary = await self._maybe_summarize()
        return {"reflection": "ok", "summary": summary}

    async def _wait(self, state: AgentState) -> dict[str, Any]:
        obs = state.get("observation", {})
        in_combat = bool(obs.get("combat_target_entity") or obs.get("aggro") or obs.get("is_dead"))
        if not in_combat:
            # Event-driven wait: block on the server until something changes.
            # `chat_mention` wakes us specifically when someone addresses us.
            await self.mcp.wait_for_event(
                ["chat_mention", "chat_message", "player_damaged", "target_dead"], timeout_ms=5000
            )
        else:
            import asyncio
            await asyncio.sleep(0.5)
        return {}

    # -- helpers -------------------------------------------------------------

    def _build_prompt(self, obs, memories, relationships, summary) -> str:
        rel_lines = []
        for other, r in (relationships or {}).items():
            rel_lines.append(f"{other}: sentiment={r['sentiment']:.2f} met={r['encounters']}x ({r['note']})")
        mem_lines = [
            f"[{m['kind']}] {sanitize_text(str(m['content']), 200)}" for m in (memories or [])[-15:]
        ]
        return (
            f"Current state: hp={obs.get('health')}/{obs.get('max_health')} "
            f"pos=({obs.get('x')},{obs.get('y')}) class={obs.get('class')} "
            f"dead={obs.get('is_dead')} sitting={obs.get('sitting')} drunk={obs.get('drunk_ticks')}\n"
            f"Nearby creatures: {obs.get('nearby_creatures')}\n"
            f"Nearby players: {obs.get('nearby_players')}\n"
            f"Recent chat: {obs.get('recent_chat')}\n"
            f"Summary: {sanitize_text(summary, 300)}\n"
            f"Relationships:\n" + "\n".join(rel_lines or ["(none)"]) + "\n"
            f"Recent memories:\n" + "\n".join(mem_lines or ["(none)"])
        )

    async def _note_relationships(self, state: AgentState) -> None:
        obs = state.get("observation", {})
        decision = state.get("decision", {})
        intent = decision.get("intent")
        players = obs.get("nearby_players") or []
        if intent in ("chat", "socialize") and players:
            other = players[0]["name"]
            await self.memory.note_relationship(self.name, other, 0.15, "chatted")
        if obs.get("combat_target_player"):
            for p in players:
                if p["player_id"] == obs.get("combat_target_player"):
                    await self.memory.note_relationship(self.name, p["name"], -0.2, "fought")

    async def _maybe_summarize(self) -> str:
        count = await self.memory.memory_count(self.name)
        if count < SUMMARY_THRESHOLD:
            return await self.memory.get_summary(self.name)
        memories = await self.memory.recall(self.name, limit=SUMMARY_THRESHOLD)
        existing = await self.memory.get_summary(self.name)
        prompt = (
            "Summarize these episodic memories into a short, durable persona summary "
            f"(existing summary: {sanitize_text(existing, 400)}). "
            "Focus on relationships formed, notable events, and long-term goals. "
            "Return at most 300 words of plain text.\n\n"
            + "\n".join(f"- {sanitize_text(str(m['content']), 300)}" for m in memories)
        )
        try:
            text = await self.llm.complete(self.config.model, [
                {"role": "user", "content": prompt},
            ], max_tokens=2000)
        except Exception as exc:  # pragma: no cover
            log.warning("summarization failed", extra={"agent": self.name, "error": str(exc)})
            text = existing
        await self.memory.summarize(self.name, text)
        await self.memory.remember(self.name, "summary", {"text": text}, importance=1.0)
        log.info("summarized memory", extra={"agent": self.name})
        return text

    # -- public --------------------------------------------------------------

    async def run_cycle(self) -> dict[str, Any]:
        """Run one full cognitive cycle (one bounded graph execution)."""
        self.cycle += 1
        config = {"configurable": {"thread_id": self.name}}
        started = time.time()
        result = await self.graph.ainvoke(
            {"cycle": self.cycle}, config=config,
        )
        decision = result.get("decision", {})
        log.info(
            "cycle",
            extra={
                "agent": self.name,
                "cycle": self.cycle,
                "intent": decision.get("intent"),
                "used_llm": result.get("used_llm"),
                "elapsed": round(time.time() - started, 2),
            },
        )
        return result
