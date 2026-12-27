import pytest

from mmoltrpg_agents.config import AgentConfig, load_agent, load_agents


def test_class_alias():
    cfg = AgentConfig(name="ragnar", **{"class": "Warrior"})
    assert cfg.char_class == "Warrior"


def test_load_agent_yaml(tmp_path):
    p = tmp_path / "ragnar.yaml"
    p.write_text(
        "name: ragnar\nclass: Warrior\nmodel: openai/gpt-4o-mini\n"
        "personality: bold\ngoals:\n  - fight\n  - drink\n"
    )
    cfg = load_agent(p)
    assert cfg.name == "ragnar"
    assert cfg.char_class == "Warrior"
    assert cfg.goals == ["fight", "drink"]


def test_load_agents_dir(tmp_path):
    (tmp_path / "a.yaml").write_text("name: a\n")
    (tmp_path / "b.yaml").write_text("name: b\n")
    agents = load_agents(tmp_path)
    assert set(agents) == {"a", "b"}


def test_system_prompt_contains_identity():
    cfg = AgentConfig(name="pip", goals=["explore"], personality="merry")
    p = cfg.system_prompt()
    assert "pip" in p and "explore" in p and "merry" in p


def test_name_defaults_to_stem(tmp_path):
    p = tmp_path / "mystery.yaml"
    p.write_text("personality: quiet\n")
    assert load_agent(p).name == "mystery"
