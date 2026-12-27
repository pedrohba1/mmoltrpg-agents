from mmoltrpg_agents.agent import Agent
from mmoltrpg_agents.config import AgentConfig, Settings
from mmoltrpg_agents.memory import MemoryStore

from tests.fakes import FakeLLM, FakeMCP


async def _make_agent(tmp_path, decision=None, status_overrides=None):
    settings = Settings(database_url=str(tmp_path / "a.db"))
    mem = MemoryStore(settings.database_url)
    await mem.open()
    cfg = AgentConfig(name="test-agent")
    mcp = FakeMCP()
    if status_overrides:
        mcp.status.update(status_overrides)
    agent = Agent(cfg, settings, mcp, FakeLLM(decision=decision), mem)
    await agent.setup()
    return agent, mem, mcp


async def test_run_cycle_llm_path(tmp_path):
    agent, mem, mcp = await _make_agent(tmp_path)
    try:
        result = await agent.run_cycle()
        assert result["used_llm"] is True
        assert result["decision"]["intent"] == "explore"
        # explore -> go
        assert any(t == "go" for t, _ in mcp.calls)
        # reflect wrote a memory
        assert await mem.memory_count("test-agent") >= 1
    finally:
        await agent.close()
        await mem.close()


async def test_run_cycle_reflex_skips_llm(tmp_path):
    # Dead agent -> respawn reflex, no LLM call.
    agent, mem, mcp = await _make_agent(tmp_path, status_overrides={"is_dead": True})
    try:
        result = await agent.run_cycle()
        assert result["used_llm"] is False
        assert result["decision"]["intent"] == "respawn"
        assert any(t == "respawn" for t, _ in mcp.calls)
    finally:
        await agent.close()
        await mem.close()


async def test_resume_after_restart(tmp_path):
    """A second agent over the same DB/thread resumes its checkpointed state."""
    db = str(tmp_path / "b.db")
    settings = Settings(database_url=db)
    cfg = AgentConfig(name="resumable")

    mem = MemoryStore(db)
    await mem.open()
    a1 = Agent(cfg, settings, FakeMCP(), FakeLLM(decision={"intent": "idle", "reasoning": "x"}), mem)
    await a1.setup()
    await a1.run_cycle()
    await a1.close()

    # "restart": a fresh agent over the same store and thread_id runs fine and
    # keeps accumulating in the shared persistent memory.
    a2 = Agent(cfg, settings, FakeMCP(), FakeLLM(decision={"intent": "idle", "reasoning": "x"}), mem)
    await a2.setup()
    await a2.run_cycle()
    await a2.close()

    assert await mem.memory_count("resumable") >= 2
    await mem.close()
