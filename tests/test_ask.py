"""The LLM API is simulated, so these tests need no key and no network."""

import httpx
import pytest
from fastapi.testclient import TestClient

from app.infrastructure.sqlite_store import SqliteVectorStore
from app.main import create_app
from tests.fakes import FakeEmbedder


@pytest.fixture(scope="module", autouse=True)
def client_app(tmp_path_factory):
    global client
    store = SqliteVectorStore(tmp_path_factory.mktemp("db") / "vectors.db")
    client = TestClient(create_app(FakeEmbedder(), store))
    yield


@pytest.fixture(autouse=True)
def fake_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.delenv("LLM_MODEL", raising=False)


def fake_provider(monkeypatch, status=200, payload=None, error=None):
    calls = []

    def post(url, **kwargs):
        calls.append({"url": url, **kwargs})
        if error:
            raise error
        return httpx.Response(status, json=payload, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    return calls


def reply(*parts):
    return {"candidates": [{"content": {"parts": list(parts)}}]}


def test_returns_answer_using_knowledge_base(monkeypatch):
    calls = fake_provider(
        monkeypatch,
        payload=reply({"text": "reasoning", "thought": True}, {"text": "Placing talent."}),
    )

    response = client.post("/ask", json={"question": "What is the mission?"})

    assert response.status_code == 200
    assert response.json() == {
        "question": "What is the mission?",
        "answer": "Placing talent.",
        "model": "gemini-3.5-flash-lite",
        "sources": response.json()["sources"],
    }
    system_text = calls[0]["json"]["systemInstruction"]["parts"][0]["text"]
    assert "brightest tech talent" in system_text
    # Only the 2 most relevant snippets are sent, not the whole knowledge base.
    assert len(response.json()["sources"]) == 2
    assert "building software means" not in system_text
    assert calls[0]["headers"] == {"x-goog-api-key": "test-key"}
    assert "test-key" not in calls[0]["url"]


@pytest.mark.parametrize(
    "body", [{}, {"question": ""}, {"question": "  "}, {"question": 5}, {"question": "a" * 1001}]
)
def test_rejects_invalid_question(monkeypatch, body):
    calls = fake_provider(monkeypatch)

    assert client.post("/ask", json=body).status_code == 422
    assert calls == []


def test_missing_key(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY")

    assert client.post("/ask", json={"question": "Hi?"}).status_code == 503


@pytest.mark.parametrize(
    "provider",
    [
        {"status": 429, "payload": {"error": "quota"}},
        {"error": httpx.ConnectTimeout("timeout")},
        {"payload": {"candidates": []}},
        {"payload": reply({"text": ""})},
    ],
)
def test_provider_failure(monkeypatch, provider):
    fake_provider(monkeypatch, **provider)

    response = client.post("/ask", json={"question": "Hi?"})

    assert response.status_code == 502
    assert response.json() == {"detail": "The LLM service failed"}


@pytest.mark.parametrize(("status", "expected_calls"), [(503, 2), (429, 2), (400, 1), (403, 1)])
def test_fallback_only_when_another_model_may_work(monkeypatch, status, expected_calls):
    calls = []

    def post(url, **kwargs):
        calls.append(url)
        request = httpx.Request("POST", url)
        if len(calls) == 1:
            return httpx.Response(status, json={"error": "x"}, request=request)
        return httpx.Response(200, json=reply({"text": "ok"}), request=request)

    monkeypatch.setattr(httpx, "post", post)

    response = client.post("/ask", json={"question": "Hi?"})

    assert len(calls) == expected_calls
    if expected_calls == 2:
        assert response.json()["model"] == "gemini-3.1-flash-lite"
    else:
        assert response.status_code == 502
