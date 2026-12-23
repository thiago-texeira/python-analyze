"""The use cases are tested with fakes: no HTTP server, provider or embedding model."""

from app.application.answer_question import AnswerQuestion
from app.application.index_knowledge import IndexKnowledge
from app.application.ports import Answer
from app.infrastructure.sqlite_store import SqliteVectorStore
from tests.fakes import FakeEmbedder


class FakeModel:
    def generate(self, system_instruction: str, prompt: str) -> Answer:
        self.received = (system_instruction, prompt)
        return Answer(text="ok", model="fake")


def test_sends_only_the_most_relevant_snippets(tmp_path):
    model, embedder, store = FakeModel(), FakeEmbedder(), SqliteVectorStore(tmp_path / "vectors.db")
    knowledge_base = "Our mission.\n\nOur services.\n\nAbout software."

    answer = AnswerQuestion(model, embedder, store, knowledge_base).execute("Which services?")

    assert answer.sources[0] == "Our services."
    assert len(answer.sources) == 2
    assert model.received[0].endswith("Context:\n" + "\n\n".join(answer.sources))
    assert model.received[1] == "Which services?"


def test_indexing_again_replaces_old_snippets(tmp_path):
    embedder, store = FakeEmbedder(), SqliteVectorStore(tmp_path / "vectors.db")
    index = IndexKnowledge(embedder, store)

    index.execute("Old mission.\n\nOld services.")
    index.execute("New mission.")

    assert store.search(embedder.embed_query("mission"), 5) == ["New mission."]
