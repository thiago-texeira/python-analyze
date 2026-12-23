"""Business rules about text. Plain Python: no framework, network or files."""

import re


def is_blank(text: str) -> bool:
    return not text.strip()


def count_words(text: str) -> int:
    """Count words, where a word is any run of characters separated by whitespace."""
    return len(text.split())


def split_snippets(text: str) -> list[str]:
    """Split a document into snippets, which are separated by blank lines."""
    return [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
