"""What the use cases need from the outside world, without saying who provides it."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Answer:
    text: str
    model: str


class LanguageModel(Protocol):
    def generate(self, system_instruction: str, prompt: str) -> Answer: ...


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class VectorStore(Protocol):
    def replace(self, snippets: list[str], embeddings: list[list[float]]) -> None:
        """Remove what is stored and save these snippets."""
        ...

    def search(self, embedding: list[float], limit: int) -> list[str]:
        """Return the snippets closest to the embedding, the best one first."""
        ...


class LLMNotConfigured(Exception):
    """The language model has no credentials."""


class LLMError(Exception):
    """The language model could not return an answer."""
