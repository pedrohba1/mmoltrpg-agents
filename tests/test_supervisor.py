from pathlib import Path

from mmoltrpg_agents.config import Settings
from mmoltrpg_agents.supervisor import Supervisor


async def test_supervisor_empty_status():
    settings = Settings(database_url="data/_test_status.db")
    sup = Supervisor(settings, {})
    assert sup.status() == {}


def test_heartbeat_touch(tmp_path):
    settings = Settings(database_url=str(tmp_path / "heart.db"))
    sup = Supervisor(settings, {})
    sup._touch_heartbeat()
    hb = Path(str(tmp_path / "heart.db")).with_name("heartbeat")
    assert hb.exists()
