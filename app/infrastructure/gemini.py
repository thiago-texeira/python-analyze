"""LanguageModel implementation for the Google AI Studio (Gemini API) REST endpoint."""

import logging
import os

import httpx

from app.application.ports import Answer, LLMError, LLMNotConfigured

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# Tried in this order. All are on the Gemini API free tier.
MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemma-4-26b-a4b-it")
# Errors where another model may still work: not found, quota, overload and server errors.
RETRY_WITH_NEXT_MODEL = {404, 429, 500, 502, 503, 504}
TIMEOUT_SECONDS = 30

logger = logging.getLogger("uvicorn.error")


def get_models() -> list[str]:
    """The models to try. LLM_MODEL, if set, goes first."""
    preferred = os.getenv("LLM_MODEL")
    models = [preferred] if preferred else []
    return models + [model for model in MODELS if model != preferred]


class GeminiModel:
    def generate(self, system_instruction: str, prompt: str) -> Answer:
        """Return the answer and the model that produced it."""
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise LLMNotConfigured("GOOGLE_API_KEY is not set")

        body = {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            # Short factual answers do not need a long reasoning step.
            "generationConfig": {"thinkingConfig": {"thinkingLevel": "minimal"}},
        }

        failures = []
        for model in get_models():
            try:
                response = httpx.post(
                    API_URL.format(model=model),
                    # The key goes in a header, so it never shows up in URLs or logs.
                    headers={"x-goog-api-key": api_key},
                    json=body,
                    timeout=TIMEOUT_SECONDS,
                )
                response.raise_for_status()
                return Answer(text=_read_answer(response), model=model)
            except httpx.HTTPStatusError as error:
                status = error.response.status_code
                failure = f"{model}: HTTP {status}: {error.response.text[:500]}"
                if status not in RETRY_WITH_NEXT_MODEL:
                    # For example an invalid key: the other models would fail too.
                    raise LLMError(failure) from error
            except httpx.HTTPError as error:
                failure = f"{model}: could not reach the provider: {error!r}"
            except LLMError as error:
                failure = f"{model}: {error}"
            logger.warning("Model failed, trying the next one. %s", failure)
            failures.append(failure)

        raise LLMError("all models failed: " + " | ".join(failures))


def _read_answer(response: httpx.Response) -> str:
    try:
        parts = response.json()["candidates"][0]["content"]["parts"]
        # Skip the model's internal reasoning, if any is returned.
        answer = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    except (KeyError, IndexError, TypeError, AttributeError, ValueError) as error:
        raise LLMError("unexpected response from the provider") from error
    if not answer:
        raise LLMError("the provider returned an empty answer")
    return answer
