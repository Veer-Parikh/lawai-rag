import pytest

from bharat_law.core.clients import check_health, close_clients, open_clients
from bharat_law.core.config import Settings


@pytest.mark.infra
async def test_health_reports_up_with_compose_running():
    clients = await open_clients(Settings())
    assert await check_health(clients) == {"qdrant": "up", "redis": "up"}
    await close_clients(clients)
