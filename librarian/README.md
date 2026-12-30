# Librarian

A RAG pipeline with hybrid search over internal docs: multi-format ingestion with three
switchable chunking strategies, dense + BM25 retrieval fused by Reciprocal Rank Fusion, a
cross-encoder reranker, grounded answers with **verified** citations, and an eval harness that
decides the architecture questions with numbers. $0 by default (local embedder and reranker,
free chat tiers; `gpt-6-astra` as the paid opt-in) over a public corpus (the FastAPI docs).

Built as a **library with a thin API**: [Foreman](https://github.com/yashchhaparwal/Agent-Orchestration-System-with-Tool-Use--Memory--and-Human-in-the-Loop)
will mount it as its `search_docs` tool, and both share the ChromaDB + `nomic-embed-text`
index format.

![Architecture overview](docs/diagrams/01-architecture-overview.png)

New here?
Read [`docs/EXPLAINED.md`](docs/EXPLAINED.md) first — the plain-language version.
Specification: [`docs/PRD.md`](docs/PRD.md) ·
[`docs/Architecture.md`](docs/Architecture.md) · [`docs/Rules.md`](docs/Rules.md) ·
[`docs/Phases.md`](docs/Phases.md) · [`docs/Design.md`](docs/Design.md) · build log:
[`docs/Memory.md`](docs/Memory.md).

```bash
uv sync --dev
uv run pytest -q && uv run ruff check . && uv run mypy
```

## Run the web app

Needs [Ollama](https://ollama.com) running, and `.env` copied from `.env.example` with at least a
Groq or Gemini key.

```bash
ollama pull nomic-embed-text
uv sync --dev --group rerank              # rerank group is optional
uv run python scripts/fetch_corpus.py     # once
uv run python scripts/seed.py             # once; resumable, slow on CPU
uv run python scripts/serve.py            # http://127.0.0.1:8000
```

The default reranker needs about 2.3 GB of memory. On a small machine set
`RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2` in `.env`.

## Deploy it

The API runs on Render's free plan and the web app on Vercel, which forwards `/v1/*` to the API.
The free plan is too small for Ollama and the reranker, so the hosted copy runs a small
embedding model (`bge-small-en-v1.5`) inside the API, skips the reranker, and downloads an index built
in advance on the `hosted-index` branch.

**Index** (only when the documents or the embedding model change):

```bash
uv sync --dev --group onnx
EMBEDDING_PROVIDER=onnx EMBEDDING_MODEL=Xenova/bge-small-en-v1.5 EMBEDDING_THREADS=4 \
  uv run python scripts/build_hosted_index.py    # writes data/hosted-index
```

Commit the contents of that folder to the root of the `hosted-index` branch.

**Render**: a Python web service with root directory `librarian`.

| Setting | Value |
|---|---|
| Build command | `uv sync --frozen --no-dev --group onnx && mkdir -p data && curl -fsSL https://codeload.github.com/yashchhaparwal/RAG-Pipeline-with-Hybrid-Search-Over-Internal-Docs/tar.gz/refs/heads/hosted-index \| tar xz --strip-components=1 -C data && uv run --no-sync python -c "from librarian.config import get_settings as s; from librarian.llm.embeddings import build_embedder as b; b(s()).embed(['ready'])"` |
| Start command | `uv run --no-sync python scripts/serve.py --host 0.0.0.0 --port $PORT` |
| Health check | `/v1/status` |
| Variables | `EMBEDDING_PROVIDER=onnx` `EMBEDDING_MODEL=Xenova/bge-small-en-v1.5` `RERANKER=none` `READ_ONLY=true` `MAX_REQUESTS_PER_MINUTE=10` `MAX_REQUESTS_PER_DAY=300` |
| Secrets | `GEMINI_API_KEY` `GROQ_API_KEY` |

The build downloads the index and the model, so a sleeping server starts without fetching either.
There is no login, so keep `READ_ONLY` and both limits on for a public server.

**Vercel**: set the Render address in `apps/web/vercel.json`, then run `vercel deploy --prod` in `apps/web`.

## Windows paths

On Windows, a deeply nested checkout can exceed the 260-character path limit and fail with
`ModuleNotFoundError`. Use a shorter folder, or set `UV_PROJECT_ENVIRONMENT` to a short path.
