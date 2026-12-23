"""VectorStore implementation with SQLite, which is included in Python."""

import json
import math
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def cosine_similarity(a: list[float], b: list[float]) -> float:
    norms = math.hypot(*a) * math.hypot(*b)
    return sum(x * y for x, y in zip(a, b)) / norms if norms else 0.0


class SqliteVectorStore:
    """Compares the question with every snippet: fine for thousands, not millions."""

    def __init__(self, path: Path) -> None:
        self._path = path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self._path)
        try:
            with connection:  # commits on success, rolls back on error
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS snippets (text TEXT, embedding TEXT)"
                )
                yield connection
        finally:
            connection.close()

    def replace(self, snippets: list[str], embeddings: list[list[float]]) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM snippets")
            connection.executemany(
                "INSERT INTO snippets VALUES (?, ?)",
                [(text, json.dumps(vector)) for text, vector in zip(snippets, embeddings)],
            )

    def search(self, embedding: list[float], limit: int) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute("SELECT text, embedding FROM snippets").fetchall()
        rows.sort(key=lambda row: cosine_similarity(embedding, json.loads(row[1])), reverse=True)
        return [text for text, _ in rows[:limit]]
