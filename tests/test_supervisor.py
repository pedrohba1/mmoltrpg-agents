from pathlib import Path

from mmoltrpg_agents.config import Settings
from mmoltrpg_agents.supervisor import Supervisor


async def test_supervisor_empty_status():
    settings = Settings(data_dir="data/_test")
    sup = Supervisor(settings, {})
    assert sup.status() == {}


def test_heartbeat_touch(tmp_path):
    settings = Settings(data_dir=str(tmp_path))
    sup = Supervisor(settings, {})
    sup._touch_heartbeat()
    assert (tmp_path / "heartbeat").exists()
