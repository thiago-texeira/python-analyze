"""Reads the knowledge base from a text file."""

from pathlib import Path

DEFAULT_PATH = Path(__file__).parent / "knowledge_base.txt"


def load_knowledge_base(path: Path = DEFAULT_PATH) -> str:
    return path.read_text(encoding="utf-8")
