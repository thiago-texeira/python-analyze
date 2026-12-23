"""Use case: turn the knowledge base into embeddings and store them."""

from app.application.ports import Embedder, VectorStore
from app.domain.text import split_snippets


class IndexKnowledge:
    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        self._embedder = embedder
        self._store = store

    def execute(self, knowledge_base: str) -> int:
        snippets = split_snippets(knowledge_base)
        if not snippets:
            raise ValueError("the knowledge base is empty")
        self._store.replace(snippets, self._embedder.embed_documents(snippets))
        return len(snippets)
