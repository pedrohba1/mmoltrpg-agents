from mmoltrpg_agents.actions import ActionLayer, build_observation, chebyshev, reflex, sanitize_text


def _obs(**overrides):
    base = {
        "my_player_id": 5, "class": "Warrior", "health": 80, "max_health": 100,
        "is_dead": False, "x": 3, "y": 4, "sitting": False, "drunk_ticks": 0,
        "damage_dealt": 0, "damage_taken": 0, "combat_target_entity": None,
        "combat_target_player": None, "attack_range": 1, "nearby_creatures": [],
        "nearby_players": [], "aggro": [], "chair": None, "keg": None,
        "recent_chat": [],
    }
    base.update(overrides)
    return base


def test_sanitize_strips_control_chars():
    assert sanitize_text("he\x00llo") == "hello"


def test_reflex_join_when_not_in_scene():
    assert reflex(_obs(my_player_id=None))["intent"] == "join"


def test_reflex_respawn_when_dead():
    assert reflex(_obs(is_dead=True))["intent"] == "respawn"


def test_reflex_fight_when_aggroed():
    obs = _obs(aggro=[{"entity_id": 7, "target_player_id": 5}])
    d = reflex(obs)
    assert d["intent"] == "fight" and d["target"] == 7


def test_reflex_retreat_when_aggroed_low_hp():
    obs = _obs(health=20, aggro=[{"entity_id": 7, "target_player_id": 5}])
    assert reflex(obs)["intent"] == "retreat"


def test_reflex_retreat_when_low_hp():
    assert reflex(_obs(health=15))["intent"] == "retreat"


def test_reflex_none_when_healthy():
    assert reflex(_obs()) is None


def test_chebyshev():
    assert chebyshev(0, 0, 3, 4) == 4
    assert chebyshev(0, 0, 1, 1) == 1


def test_build_observation_sanitizes():
    obs = build_observation(
        {"my_player_id": 5, "health": 80, "max_health": 100, "is_dead": False,
         "x": 1, "y": 1, "entities": [{"entity_id": 1, "display_name": "G\x00b", "category": "Creature",
                                        "x": 2, "y": 2, "current_health": 10, "max_health": 10}],
         "players": [], "aggro": [], "sitting": False, "drunk_ticks": 0, "attack_range": 1},
        [],
    )
    assert obs["nearby_creatures"][0]["name"] == "Gb"


async def test_action_layer_chat(mocker):
    from tests.fakes import FakeMCP
    mcp = FakeMCP()
    layer = ActionLayer(mcp)
    await layer.execute({"intent": "chat", "message": "hi there"})
    assert any(t == "chat" for t, _ in mcp.calls)


async def test_action_layer_autoattack_picks_nearest(mocker):
    from tests.fakes import FakeMCP
    mcp = FakeMCP()
    layer = ActionLayer(mcp)
    await layer.execute({"intent": "fight", "target": None})
    # nearest creature is entity 100
    assert any(t == "autoattack" and a.get("entity_id") == 100 for t, a in mcp.calls)
