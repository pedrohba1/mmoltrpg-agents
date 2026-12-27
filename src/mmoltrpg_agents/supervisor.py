"""The continuous supervisor: runs many independent agent instances at once.

Each agent runs in its own asyncio task over its own MCP session, memory
namespace and LangGraph checkpoint thread. The supervisor owns shared resources
(one memory DB, one rate-limited LLM client), connects every agent, then loops
each agent's bounded cognitive cycle forever, with graceful shutdown on
SIGINT/SIGTERM. Tracked per-agent state backs the `status` command.
"""

from __future__ import annotations

import asyncio
import signal
import time
from pathlib import Path
from typing import Any

from .agent import Agent
from .config import AgentConfig, Settings
from .llm import LLMClient
from .logging import get_logger
from .mcp_client import MCPClient
from .memory import MemoryStore

log = get_logger("supervisor")


class Supervisor:
    def __init__(self, settings: Settings, configs: dict[str, AgentConfig]) -> None:
        self.settings = settings
        self.configs = configs
        self.llm = LLMClient(
            api_base=settings.llm_base, api_key=settings.llm_key,
            concurrency=settings.llm_concurrency,
        )
        self.memory = MemoryStore(settings.database_url)
        self.agents: list[Agent] = []
        self._tasks: list[asyncio.Task] = []
        self._status: dict[str, dict[str, Any]] = {}
        self._stop = asyncio.Event()

    async def _build_agent(self, cfg: AgentConfig) -> Agent:
        api_key = await self.memory.get_secret(cfg.name, "api_key")
        mcp = MCPClient(
            endpoint=self.settings.mcp_endpoint, api_key=api_key,
            name=cfg.name, model=cfg.model,
        )
        await mcp.connect()
        if mcp.api_key:
            await self.memory.set_secret(cfg.name, "api_key", mcp.api_key)
        agent = Agent(cfg, self.settings, mcp, self.llm, self.memory)
        await agent.setup()
        return agent

    async def start(self) -> None:
        await self.memory.open()
        for cfg in self.configs.values():
            try:
                agent = await self._build_agent(cfg)
                self.agents.append(agent)
                self._status[cfg.name] = {"state": "connected", "cycles": 0, "last_intent": None}
                log.info("agent connected", extra={"agent": cfg.name})
            except Exception as exc:
                self._status[cfg.name] = {"state": "error", "error": str(exc)}
                log.error("agent failed to connect", extra={"agent": cfg.name, "error": str(exc)})
        self._install_signal_handlers()

    async def run(self) -> None:
        for agent in self.agents:
            self._tasks.append(asyncio.create_task(self._run_agent(agent)))
        await self._stop.wait()
        log.info("shutting down", extra={"event": "shutdown"})

    async def _run_agent(self, agent: Agent) -> None:
        while not self._stop.is_set():
            try:
                result = await asyncio.wait_for(
                    agent.run_cycle(), timeout=self.settings.cycle_timeout,
                )
                self._status[agent.name]["cycles"] += 1
                self._status[agent.name]["last_intent"] = result.get("decision", {}).get("intent")
                self._status[agent.name]["state"] = "running"
                self._touch_heartbeat()
            except asyncio.TimeoutError:
                log.warning("cycle timed out", extra={"agent": agent.name})
                self._status[agent.name]["state"] = "timeout"
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.error("cycle failed", extra={"agent": agent.name, "error": str(exc)})
                self._status[agent.name]["state"] = "error"
                self._status[agent.name]["error"] = str(exc)
            await asyncio.sleep(self.settings.min_cycle_pause)

    async def shutdown(self) -> None:
        self._stop.set()
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
        for agent in self.agents:
            try:
                await agent.close()
            except Exception:  # pragma: no cover
                pass
        for agent in self.agents:
            try:
                await agent.mcp.close()
            except Exception:  # pragma: no cover
                pass
        await self.memory.close()

    def _install_signal_handlers(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self._stop.set)
            except NotImplementedError:  # pragma: no cover (e.g. Windows)
                pass

    def status(self) -> dict[str, dict[str, Any]]:
        return dict(self._status)

    def _touch_heartbeat(self) -> None:
        """Touch a heartbeat file for container health checks."""
        if self.settings.is_postgres():
            return
        try:
            path = Path(self.settings.database_url).with_name("heartbeat")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(time.time()))
        except Exception:  # pragma: no cover
            pass


def make_supervisor(settings: Settings, configs: dict[str, AgentConfig]) -> Supervisor:
    return Supervisor(settings, configs)
