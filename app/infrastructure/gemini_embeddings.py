"""Embedder implementation for the Gemini API. Nothing to install or download."""

import os
import time

import httpx

from app.application.ports import LLMError, LLMNotConfigured

MODEL = "gemini-embedding-2"
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:batchEmbedContents"
RETRY_STATUS = {429, 500, 502, 503, 504}
ATTEMPTS = 3
TIMEOUT_SECONDS = 30


class GeminiEmbedder:
    # This model takes the task as part of the text, and documents and queries differ.
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([f"title: none | text: {text}" for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([f"task: search result | query: {text}"])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise LLMNotConfigured("GOOGLE_API_KEY is not set")

        body = {
            "requests": [
                {"model": f"models/{MODEL}", "content": {"parts": [{"text": text}]}}
                for text in texts
            ]
        }

        for attempt in range(1, ATTEMPTS + 1):
            try:
                response = httpx.post(
                    API_URL,
                    headers={"x-goog-api-key": api_key},
                    json=body,
                    timeout=TIMEOUT_SECONDS,
                )
                response.raise_for_status()
                vectors = [item["values"] for item in response.json()["embeddings"]]
            except httpx.HTTPStatusError as error:
                status = error.response.status_code
                if status in RETRY_STATUS and attempt < ATTEMPTS:
                    time.sleep(attempt)
                    continue
                raise LLMError(
                    f"embeddings: HTTP {status}: {error.response.text[:500]}"
                ) from error
            except httpx.HTTPError as error:
                raise LLMError(f"embeddings: could not reach the provider: {error!r}") from error
            except (KeyError, TypeError, ValueError) as error:
                raise LLMError("embeddings: unexpected response from the provider") from error

            if len(vectors) != len(texts):
                raise LLMError("embeddings: the provider returned the wrong number of vectors")
            return vectors
