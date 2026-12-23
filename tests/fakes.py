"""A predictable embedder, so the tests do not download a model."""

KEYWORDS = ("mission", "services", "software")


class FakeEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # One dimension per keyword. The small constant avoids all-zero vectors.
        # "mission" also leans a little to "services", so the ranking has no ties.
        vectors = []
        for text in texts:
            words = text.lower()
            vector = [float(keyword in words) + 0.01 for keyword in KEYWORDS]
            if "mission" in words:
                vector[1] += 0.2
            vectors.append(vector)
        return vectors
