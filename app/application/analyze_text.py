"""Use case: analyze a text."""

from app.domain.text import count_words


class AnalyzeText:
    def execute(self, text: str) -> int:
        return count_words(text)
