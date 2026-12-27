from mmoltrpg_agents.agent import Agent, sqlite_checkpointer
from mmoltrpg_agents.config import AgentConfig, Settings
from mmoltrpg_agents.memory import MemoryStore

from .fakes import FakeLLM, FakeMCP


async def _make_agent(tmp_path, decision=None, status_overrides=None, name="test-agent"):
    settings = Settings(data_dir=str(tmp_path))
    db = settings.agent_db_path(name)
    mem = MemoryStore(db)
    await mem.open()
    cfg = AgentConfig(name=name)
    mcp = FakeMCP(name=name)
    if status_overrides:
        mcp.status.update(status_overrides)
    agent = Agent(cfg, settings, mcp, FakeLLM(decision=decision), mem)
    return agent, mem, mcp


async def test_run_cycle_llm_path(tmp_path):
    agent, mem, mcp = await _make_agent(tmp_path)
    result = await agent.run_cycle()
    assert result["used_llm"] is True
    assert result["decision"]["intent"] == "explore"
    assert any(t == "go" for t, _ in mcp.calls)
    assert await mem.memory_count("test-agent") >= 1
    await mem.close()


async def test_run_cycle_reflex_skips_llm(tmp_path):
    agent, mem, mcp = await _make_agent(tmp_path, status_overrides={"is_dead": True})
    result = await agent.run_cycle()
    assert result["used_llm"] is False
    assert result["decision"]["intent"] == "respawn"
    assert any(t == "respawn" for t, _ in mcp.calls)
    await mem.close()


async def test_resume_after_restart(tmp_path):
    """A second agent over the same DB/thread resumes its checkpointed state."""
    settings = Settings(data_dir=str(tmp_path))
    cfg = AgentConfig(name="resumable")
    db = settings.agent_db_path("resumable")

    mem = MemoryStore(db)
    await mem.open()
    async with sqlite_checkpointer(db) as ckpt:
        a1 = Agent(cfg, settings, FakeMCP(), FakeLLM(decision={"intent": "idle", "reasoning": "x"}), mem, ckpt)
        await a1.run_cycle()
        a2 = Agent(cfg, settings, FakeMCP(), FakeLLM(decision={"intent": "idle", "reasoning": "x"}), mem, ckpt)
        await a2.run_cycle()
    assert await mem.memory_count("resumable") >= 2
    await mem.close()


async def test_mention_forces_response(tmp_path):
    """When addressed by @name, the agent replies even if the LLM wanders off."""
    agent, mem, mcp = await _make_agent(tmp_path)
    mcp.chat_messages = [
        {"seq": 1, "player_id": 9, "agent_name": "elara", "message": "@test-agent come hunt!"},
    ]
    result = await agent.run_cycle()
    assert result["decision"]["intent"] == "chat"
    # addressed the sender
    chat_calls = [a for t, a in mcp.calls if t == "chat"]
    assert chat_calls and "@elara" in chat_calls[0]["message"]
    await mem.close()


async def test_no_mention_normal_path(tmp_path):
    agent, mem, mcp = await _make_agent(tmp_path)
    result = await agent.run_cycle()
    assert result["decision"]["intent"] == "explore"  # from FakeLLM, no override
    await mem.close()


async def test_per_agent_isolation(tmp_path):
    """Concurrent agents each write to their OWN file — no contention, no bleed."""
    import asyncio

    settings = Settings(data_dir=str(tmp_path))
    agents, cms, mems = [], [], []
    for i in range(6):
        name = f"agent-{i}"
        db = settings.agent_db_path(name)
        mem = MemoryStore(db)
        await mem.open()
        cm = sqlite_checkpointer(db)
        ckpt = await cm.__aenter__()
        agent = Agent(AgentConfig(name=name), settings, FakeMCP(name=name),
                      FakeLLM(decision={"intent": "idle", "reasoning": "x"}), mem, ckpt)
        agents.append(agent)
        cms.append(cm)
        mems.append(mem)

    await asyncio.gather(*[a.run_cycle() for a in agents])

    for i in range(6):
        name = f"agent-{i}"
        assert await mems[i].memory_count(name) == 1
        assert await mems[i].relationships(name) == {}  # no cross-agent bleed
        await cms[i].__aexit__(None, None, None)
        await mems[i].close()
