# python-analyze
String content analyze API

## Run (Windows PowerShell, Python 3.10+)

For `/ask`, copy `.env.example` to `.env` and set your Google AI Studio key.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
```

Interactive docs: http://127.0.0.1:8000/docs

Tests: `python -m pytest`

## API

`POST /analyze` with `{"text": "hello world"}` returns `200` and `{"word_count": 2}`.

It returns `422` when `text` is missing, is not a string, is empty or has only whitespace,
or when the body is not valid JSON.

A word is any run of characters separated by whitespace, so `well-known` is 1 word
and a lone `-` also counts as 1.

`POST /ask` with `{"question": "What is BEON.tech mission?"}` returns `200` and
`{"question": "...", "answer": "...", "model": "gemini-3.5-flash-lite", "sources": ["..."]}`.
`sources` are the snippets that were sent to the LLM.

It returns `422` for an invalid question (same rules as `/analyze`, up to 1000 characters),
`503` when the key is missing and `502` when the LLM service fails (see the server log).

## Architecture and why

| Choice | Why |
| --- | --- |
| FastAPI | Validates the body from type hints and generates the `/docs` page, with little code. |
| Pydantic `StrictStr` | States in the type that only a real string is accepted, with no conversion. |
| `field_validator` | Rejects blank text before the endpoint runs, so the endpoint has no `if` checks. |
| Uvicorn | The ASGI server that runs the FastAPI app. |
| pytest + `TestClient` | Tests the endpoint without starting a server. |
| Gemini API free tier with fallback | Nothing to download, and a busy model does not fail the request. It does need an API key. Order: `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, then the open-weight `gemma-4-26b-a4b-it`. Set `LLM_MODEL` to try another one first. |
| RAG | Only the 2 snippets closest to the question go to the LLM, so the prompt does not grow with the knowledge base. |
| `gemini-embedding-2` | Same key as the LLM, nothing to install or download, and it handles several languages. |
| SQLite vector store | Included in Python, so it has no packages that can fail to install. Saved in `vectors.db`. It compares every snippet, which is fine for a small knowledge base. |
| `httpx` REST call | It is one request, so no SDK is needed. |

## RAG flow

1. On the first question, `knowledge_base.txt` is split into snippets (separated by blank lines).
2. Each snippet gets an embedding, saved in SQLite.
3. For each question, its embedding is used to find the 2 closest snippets.
4. Only those snippets and the question are sent to the LLM.

Restart the server after editing the knowledge base.

## Project structure (clean architecture)

Dependencies point inwards: `api` and `infrastructure` depend on `application`,
which depends on `domain`. The inner layers never import the outer ones.

| Path | What it does |
| --- | --- |
| `app/domain/` | Business rules in plain Python: blank text and word count. |
| `app/application/` | Use cases (`AnalyzeText`, `IndexKnowledge`, `AnswerQuestion`) and `ports.py`, the interfaces they need. |
| `app/infrastructure/` | External details: the Gemini API, the embedding API, SQLite and the knowledge base file. |
| `app/api/` | HTTP: routes, request and response validation, status codes. |
| `app/main.py` | Creates the objects and connects them. |
