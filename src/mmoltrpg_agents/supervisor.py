"""The continuous supervisor: runs many independent agent instances at once.

Each agent runs in its own asyncio task over its own MCP session, its own
SQLite file (`<data_dir>/<name>.db`, holding both memory and LangGraph
checkpoints), and its own LangGraph checkpoint thread. Nothing is shared
between agents except the rate-limited LLM client, so they contend for no
file and operate fully in parallel. Graceful shutdown on SIGINT/SIGTERM closes
each agent's MCP session, memory DB and checkpointer cleanly.
"""

from __future__ import annotations

import asyncio
import signal
import time
from pathlib import Path
from typing import Any

from .agent import Agent, postgres_checkpointer, sqlite_checkpointer
from .config import AgentConfig, Settings
from .llm import LLMClient
from .logging import get_logger
from .mcp_client import MCPClient, ReconnectFailed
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
        self.agents: list[Agent] = []
        self._resources: list[tuple[MemoryStore, Any | None]] = []
        self._tasks: list[asyncio.Task] = []
        self._status: dict[str, dict[str, Any]] = {}
        self._stop = asyncio.Event()
        self._shared_ckpt_cm = None
        self._shared_checkpointer = None

    async def _build_agent(self, cfg: AgentConfig):
        db = self.settings.agent_db_path(cfg.name)
        memory = MemoryStore(db)
        await memory.open()
        ckpt_cm = None
        try:
            api_key = await memory.get_secret(cfg.name, "api_key")
            mcp = MCPClient(
                endpoint=self.settings.mcp_endpoint, api_key=api_key,
                name=cfg.name, model=cfg.model, char_class=cfg.char_class,
            )
            if self.settings.is_postgres():
                ckpt = self._shared_checkpointer
            else:
                ckpt_cm = sqlite_checkpointer(db)
                ckpt = await ckpt_cm.__aenter__()
            agent = Agent(cfg, self.settings, mcp, self.llm, memory, ckpt)
            return agent, memory, ckpt_cm
        except Exception:
            if ckpt_cm is not None:
                try:
                    await ckpt_cm.__aexit__(None, None, None)
                except Exception:  # pragma: no cover
                    pass
            await memory.close()
            raise

    async def start(self) -> None:
        if self.settings.is_postgres():
            self._shared_ckpt_cm = postgres_checkpointer(self.settings)
            self._shared_checkpointer = await self._shared_ckpt_cm.__aenter__()
        for cfg in self.configs.values():
            try:
                agent, memory, ckpt_cm = await self._build_agent(cfg)
                self.agents.append(agent)
                self._resources.append((memory, ckpt_cm))
                self._status[cfg.name] = {"state": "starting", "cycles": 0, "last_intent": None}
            except Exception as exc:
                self._status[cfg.name] = {"state": "error", "error": str(exc)}
                log.error("agent failed to build", extra={"agent": cfg.name, "error": str(exc)})
        self._install_signal_handlers()

    async def run(self) -> None:
        for agent in self.agents:
            self._tasks.append(asyncio.create_task(self._run_agent(agent)))
        await self._stop.wait()
        log.info("shutting down", extra={"event": "shutdown"})

    async def _connect(self, agent: Agent) -> None:
        """Connect with exponential backoff, entirely within this agent's task."""
        backoff = 1.0
        while not self._stop.is_set():
            try:
                await agent.mcp.connect()
                if agent.mcp.api_key:
                    await agent.memory.set_secret(agent.name, "api_key", agent.mcp.api_key)
                self._status[agent.name]["state"] = "connected"
                log.info("agent connected", extra={"agent": agent.name})
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._status[agent.name]["state"] = "reconnecting"
                log.warning("connect failed; retrying",
                            extra={"agent": agent.name, "error": str(exc)})
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30.0)

    async def _run_agent(self, agent: Agent) -> None:
        await self._connect(agent)
        try:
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
                except ReconnectFailed as exc:
                    log.warning("rebuilding MCP client", extra={"agent": agent.name, "error": str(exc)})
                    await self._rebuild_mcp(agent)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    log.error("cycle failed", extra={"agent": agent.name, "error": str(exc)})
                    self._status[agent.name]["state"] = "error"
                    self._status[agent.name]["error"] = str(exc)
                await asyncio.sleep(self.settings.min_cycle_pause)
        finally:
            # Same task as connect() -> safe to exit the session here.
            await agent.mcp.close()

    async def _rebuild_mcp(self, agent: Agent) -> None:
        """Tear down a wedged MCP client and reconnect with a fresh one."""
        try:
            await agent.mcp.close()
        except Exception:  # pragma: no cover
            pass
        api_key = await agent.memory.get_secret(agent.name, "api_key")
        new_mcp = MCPClient(
            endpoint=self.settings.mcp_endpoint, api_key=api_key,
            name=agent.name, model=agent.config.model,
            char_class=agent.config.char_class,
        )
        agent.replace_mcp(new_mcp)
        await self._connect(agent)

    async def shutdown(self) -> None:
        self._stop.set()
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
        for memory, ckpt_cm in self._resources:
            if ckpt_cm is not None:
                try:
                    await ckpt_cm.__aexit__(None, None, None)
                except Exception:  # pragma: no cover
                    pass
            await memory.close()
        if self._shared_ckpt_cm is not None:
            try:
                await self._shared_ckpt_cm.__aexit__(None, None, None)
            except Exception:  # pragma: no cover
                pass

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
        try:
            path = Path(self.settings.data_dir) / "heartbeat"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(time.time()))
        except Exception:  # pragma: no cover
            pass


def make_supervisor(settings: Settings, configs: dict[str, AgentConfig]) -> Supervisor:
    return Supervisor(settings, configs)
