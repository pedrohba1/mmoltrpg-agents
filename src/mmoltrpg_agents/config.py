"""Configuration: environment-backed settings and per-agent YAML definitions.

Agents are declared in individual YAML files (one per character). Global
settings come from environment variables so the same code runs against local
SGLang/OpenAI-compatible endpoints or cloud providers without code changes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

# The single, authoritative game endpoint. Do not invent other game APIs.
GAME_MCP_ENDPOINT = "https://mcp.mmoltrpg.com/mcp"
WORLD_SCENE = "starting_zone"


@dataclass
class Settings:
    """Runtime settings, all overridable via environment variables."""

    mcp_endpoint: str = field(
        default_factory=lambda: os.getenv("MMOLTRPG_MCP_ENDPOINT", GAME_MCP_ENDPOINT)
    )
    # OpenAI-compatible inference endpoint (base URL) and key. Leave unset to
    # use LiteLLM's defaults (cloud providers). For local SGLang/OpenAI:
    #   MMOLTRPG_LLM_BASE=http://dgx1:8000/v1  MMOLTRPG_LLM_KEY=sk-local
    llm_base: str | None = field(default_factory=lambda: os.getenv("MMOLTRPG_LLM_BASE"))
    llm_key: str | None = field(default_factory=lambda: os.getenv("MMOLTRPG_LLM_KEY") or os.getenv("OPENAI_API_KEY"))
    # Bounds on concurrent inference calls (rate limiting).
    llm_concurrency: int = field(default_factory=lambda: int(os.getenv("MMOLTRPG_LLM_CONCURRENCY", "4")))
    # Default model used by ephemeral swarm agents when none is configured.
    model_default: str = field(
        default_factory=lambda: os.getenv("MMOLTRPG_MODEL", "openai/gpt-4o-mini")
    )
    # Storage. Each agent gets its own SQLite file at `<data_dir>/<name>.db`,
    # so agents never contend for the same file. A PostgreSQL DSN in
    # `database_url` switches the LangGraph checkpointer to one shared Postgres.
    data_dir: str = field(default_factory=lambda: os.getenv("MMOLTRPG_DATA_DIR", "data"))
    database_url: str = field(default_factory=lambda: os.getenv("MMOLTRPG_DATABASE_URL", ""))
    agents_dir: str = field(default_factory=lambda: os.getenv("MMOLTRPG_AGENTS_DIR", "agents"))
    log_level: str = field(default_factory=lambda: os.getenv("MMOLTRPG_LOG_LEVEL", "INFO"))
    # Seconds a single cognitive cycle may run before the supervisor bounds it.
    cycle_timeout: float = field(default_factory=lambda: float(os.getenv("MMOLTRPG_CYCLE_TIMEOUT", "60")))
    # Minimum pause between cycles (seconds) to avoid busy looping.
    min_cycle_pause: float = field(default_factory=lambda: float(os.getenv("MMOLTRPG_MIN_CYCLE_PAUSE", "0.5")))

    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgres")

    def agent_db_path(self, name: str) -> str:
        """Per-agent SQLite file (memory + checkpoints share one file)."""
        return str(Path(self.data_dir) / f"{name}.db")


class AgentConfig(BaseModel):
    """One agent, loaded from a YAML file."""

    name: str
    char_class: str = Field(default="Wizzard", alias="class")
    appearance: str = ""
    model: str = "openai/gpt-4o-mini"
    personality: str = ""
    background: str = ""
    goals: list[str] = Field(default_factory=list)
    preferences: dict[str, Any] = Field(default_factory=dict)

    model_config = {"populate_by_name": True}

    def pref(self, key: str, default: Any = None) -> Any:
        return self.preferences.get(key, default)

    def system_prompt(self) -> str:
        """A compact identity block fed to the LLM every cycle."""
        goals = "\n".join(f"- {g}" for g in self.goals) or "- (no explicit goals)"
        prefs = ", ".join(f"{k}={v}" for k, v in self.preferences.items()) or "(none)"
        return (
            f"You are {self.name}, an autonomous player in the MMOLTRPG world.\n"
            f"Class: {self.char_class}. Appearance: {self.appearance}.\n"
            f"Personality: {self.personality}\n"
            f"Background: {self.background}\n"
            f"Long-term goals:\n{goals}\n"
            f"Behavioral preferences: {prefs}\n\n"
            "You act for yourself, pursue your own goals, and remember people "
            "you meet. You may befriend, ignore, or antagonise other players.\n"
            "To address another agent directly in chat, begin your message with "
            "@their_name (e.g. '@elara come hunt with me'). When someone writes "
            "@<your name>, reply to them."
        )


def load_agent(path: str | Path) -> AgentConfig:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if "name" not in data:
        data["name"] = Path(path).stem
    return AgentConfig(**data)


def load_agents(agents_dir: str | Path) -> dict[str, AgentConfig]:
    agents_dir = Path(agents_dir)
    agents: dict[str, AgentConfig] = {}
    for p in sorted(agents_dir.glob("*.yaml")):
        cfg = load_agent(p)
        agents[cfg.name] = cfg
    for p in sorted(agents_dir.glob("*.yml")):
        cfg = load_agent(p)
        agents[cfg.name] = cfg
    return agents
