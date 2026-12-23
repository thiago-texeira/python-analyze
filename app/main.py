"""Composition root: the only place that chooses implementations and connects the layers."""

from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI

from app.api.routes import create_router
from app.application.analyze_text import AnalyzeText
from app.application.answer_question import AnswerQuestion
from app.application.ports import Embedder, VectorStore
from app.infrastructure.gemini import GeminiModel
from app.infrastructure.gemini_embeddings import GeminiEmbedder
from app.infrastructure.knowledge_file import load_knowledge_base
from app.infrastructure.sqlite_store import SqliteVectorStore

VECTOR_DB_PATH = Path(__file__).parent.parent / "vectors.db"

# Reads GOOGLE_API_KEY from the .env file, if there is one.
load_dotenv()


def create_app(embedder: Embedder | None = None, store: VectorStore | None = None) -> FastAPI:
    """Build the application. Tests pass their own embedder and store."""
    answer_question = AnswerQuestion(
        GeminiModel(),
        embedder or GeminiEmbedder(),
        store or SqliteVectorStore(VECTOR_DB_PATH),
        load_knowledge_base(),
    )

    app = FastAPI(title="python-analyze")
    app.include_router(create_router(AnalyzeText(), answer_question))
    return app


app = create_app()
