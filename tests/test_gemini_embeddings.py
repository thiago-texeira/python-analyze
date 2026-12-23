import httpx

from app.infrastructure.gemini_embeddings import GeminiEmbedder


def test_retries_when_busy_and_reads_the_vectors(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs["json"])
        request = httpx.Request("POST", url)
        if len(calls) == 1:
            return httpx.Response(503, request=request)
        return httpx.Response(200, json={"embeddings": [{"values": [1.0, 2.0]}]}, request=request)

    monkeypatch.setattr(httpx, "post", post)

    assert GeminiEmbedder().embed_query("Hi?") == [1.0, 2.0]
    assert len(calls) == 2
    text = calls[0]["requests"][0]["content"]["parts"][0]["text"]
    assert text == "task: search result | query: Hi?"
