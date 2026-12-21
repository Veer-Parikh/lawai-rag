import time

from bharat_law.core.clients import check_health, close_clients, open_clients
from bharat_law.core.config import Settings


async def test_health_reports_down_quickly_when_unreachable():
    s = Settings(qdrant={"url": "http://127.0.0.1:1", "grpc_port": 2, "prefer_grpc": False},
                 redis={"url": "redis://127.0.0.1:1/0"})
    clients = await open_clients(s)
    t0 = time.perf_counter()
    status = await check_health(clients, timeout_s=0.5)
    await close_clients(clients)
    assert status == {"qdrant": "down", "redis": "down"}
    assert time.perf_counter() - t0 < 3
