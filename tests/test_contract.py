import logging
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from gateway.main import app

HEADERS = {"Authorization": "Bearer key-a", "X-Feature": "search"}
BODY = {"model": "chat", "messages": [{"role": "user", "content": "secret-prompt"}]}


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("GATEWAY_PROFILE", "sim")
    monkeypatch.setenv("TENANT_ALPHA_KEY", "key-a")
    monkeypatch.setenv("TENANT_BETA_KEY", "key-b")
    with TestClient(app) as test_client:
        yield test_client


def post(client: TestClient, headers: dict | None = None, **changes: object):
    return client.post(
        "/v1/chat/completions",
        headers=HEADERS if headers is None else headers,
        json={**BODY, **changes},
    )


def test_good_request_gets_the_stub_answer_and_a_request_id(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="gateway"):
        response = post(client)

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"]
    assert response.headers["x-request-id"] in caplog.text
    assert "secret-prompt" not in caplog.text
    assert "key-a" not in caplog.text


@pytest.mark.parametrize(
    ("headers", "changes", "status", "param"),
    [
        ({"X-Feature": "search"}, {}, 401, "Authorization"),
        ({**HEADERS, "Authorization": "Bearer no"}, {}, 401, "Authorization"),
        ({"Authorization": "Bearer key-a"}, {}, 400, "X-Feature"),
        ({**HEADERS, "X-Feature": "other"}, {}, 400, "X-Feature"),
        (HEADERS, {"model": "gpt-4"}, 400, "model"),
        (HEADERS, {"stream": True}, 400, "stream"),
        (HEADERS, {"max_tokens": 100_000}, 400, "max_tokens"),
        (HEADERS, {"messages": []}, 400, "messages"),
        (HEADERS, {"messages": "not a list"}, 400, "messages"),
        (
            HEADERS,
            {"messages": [{"role": "user", "content": "x" * 20_000}]},
            400,
            "messages",
        ),
    ],
)
def test_bad_request_is_refused_and_names_the_problem(
    client: TestClient, headers: dict, changes: dict, status: int, param: str
) -> None:
    response = post(client, headers, **changes)

    assert response.status_code == status
    assert response.json()["error"]["param"] == param
    assert response.json()["error"]["message"]
    assert response.headers["x-should-retry"] == "false"
    assert response.headers["x-request-id"]
