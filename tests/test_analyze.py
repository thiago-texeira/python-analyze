import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("hello", 1),
        ("hello world", 2),
        ("  several   spaces  here  ", 3),
        ("line one\nline\ttwo", 4),
        ("ação rápida", 2),
        ("123", 1),
    ],
)
def test_counts_words(text, expected):
    response = client.post("/analyze", json={"text": text})

    assert response.status_code == 200
    assert response.json() == {"word_count": expected}


@pytest.mark.parametrize(
    "body",
    [
        {"text": ""},
        {"text": "   \n\t "},
        {"text": 123},
        {"text": True},
        {"text": None},
        {"text": ["hello"]},
        {},
    ],
)
def test_rejects_invalid_input(body):
    response = client.post("/analyze", json=body)

    assert response.status_code == 422


def test_rejects_malformed_json():
    response = client.post(
        "/analyze", content="{not json", headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422
