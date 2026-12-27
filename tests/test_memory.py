import pytest

from mmoltrpg_agents.memory import MemoryStore


@pytest.fixture
async def store(tmp_path):
    s = MemoryStore(tmp_path / "test.db")
    await s.open()
    yield s
    await s.close()


async def test_remember_and_recall(store):
    await store.remember("ragnar", "cycle", {"intent": "fight"}, importance=0.9)
    await store.remember("ragnar", "chat", "hello", importance=0.5)
    mems = await store.recall("ragnar")
    assert len(mems) == 2
    # newest first
    assert mems[0]["kind"] == "chat"


async def test_recall_parses_json(store):
    await store.remember("ragnar", "cycle", {"a": 1})
    mems = await store.recall("ragnar")
    assert mems[0]["content"] == {"a": 1}


async def test_relationships(store):
    await store.note_relationship("ragnar", "elara", 0.2, "chatted")
    await store.note_relationship("ragnar", "elara", -0.1, "fought")
    rels = await store.relationships("ragnar")
    assert rels["elara"]["sentiment"] == pytest.approx(0.1)
    assert rels["elara"]["encounters"] == 2


async def test_summary(store):
    await store.summarize("ragnar", "a fighter")
    assert await store.get_summary("ragnar") == "a fighter"
    assert await store.memory_count("ragnar") == 0


async def test_secrets(store):
    assert await store.get_secret("ragnar", "api_key") is None
    await store.set_secret("ragnar", "api_key", "abc123")
    assert await store.get_secret("ragnar", "api_key") == "abc123"
