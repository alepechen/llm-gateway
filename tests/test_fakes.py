import asyncio
from collections.abc import Iterator

import httpx2
import pytest
from fastapi.testclient import TestClient

import fakes.app
from fakes.app import create_app

REQUEST = {"model": "x", "messages": [{"role": "user", "content": "hello"}]}


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app("fake-a")) as test_client:
        yield test_client


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Records requested delays instead of waiting for them."""
    recorded: list[float] = []

    async def sleep(seconds: float) -> None:
        recorded.append(seconds)

    monkeypatch.setattr(fakes.app.asyncio, "sleep", sleep)
    return recorded


def chaos(client: TestClient, **changes: object) -> None:
    client.post("/chaos", json=changes).raise_for_status()


def call(client: TestClient):
    return client.post("/v1/chat/completions", json=REQUEST)


@pytest.mark.parametrize("status", [401, 429, 500])
def test_each_error_status_switches_on_and_off(client: TestClient, status: int) -> None:
    chaos(client, error_rate=1.0, status=status, retry_after=7)
    failed = call(client)
    chaos(client, error_rate=0.0)

    assert failed.status_code == status
    assert failed.headers.get("retry-after") == ("7" if status == 429 else None)
    assert call(client).status_code == 200


def test_content_filter_switches_on_and_off(client: TestClient) -> None:
    chaos(client, content_filter=True)
    filtered = call(client).json()["choices"][0]
    chaos(client, content_filter=False)

    assert filtered["finish_reason"] == "content_filter"
    assert filtered["message"]["content"] is None
    assert call(client).json()["choices"][0]["finish_reason"] == "stop"


def test_latency_on_every_nth_call(client: TestClient, sleeps: list[float]) -> None:
    chaos(client, latency_ms=1200, latency_every=3)

    for _ in range(6):
        call(client)

    assert sleeps == [1.2, 1.2]


def test_hang_lasts_until_switched_off() -> None:
    async def scenario() -> int:
        transport = httpx2.ASGITransport(app=create_app("fake-a"))
        async with httpx2.AsyncClient(transport=transport, base_url="http://f") as c:
            await c.post("/chaos", json={"hang": True})
            pending = asyncio.create_task(c.post("/v1/chat/completions", json=REQUEST))
            done, _ = await asyncio.wait({pending}, timeout=0.3)
            assert not done
            await c.post("/chaos", json={"hang": False})
            return (await asyncio.wait_for(pending, timeout=2)).status_code

    assert asyncio.run(scenario()) == 200


def test_reset_restores_defaults_and_zeroes_the_count(client: TestClient) -> None:
    defaults = client.get("/chaos").json()
    chaos(client, error_rate=1.0, status=401, latency_every=5, content_filter=True)
    call(client)
    assert client.get("/chaos").json()["calls"] == 1

    client.post("/chaos/reset")

    assert client.get("/chaos").json() == defaults


def test_changing_one_fake_leaves_the_others_alone() -> None:
    with TestClient(create_app("fake-a")) as a, TestClient(create_app("fake-b")) as b:
        chaos(a, error_rate=1.0)

        assert call(a).status_code == 500
        assert call(b).status_code == 200
        assert b.get("/chaos").json()["error_rate"] == 0.0
