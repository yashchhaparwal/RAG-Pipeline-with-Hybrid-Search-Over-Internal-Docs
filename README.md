<div align="center">

<img src="docs/media/banner.svg" alt="Librarian: ask your documents, trust the citations" width="100%">

**Ask your documents a question. Get an answer where every citation has been checked, or an honest "I'm not sure".**

[![Live demo](https://img.shields.io/badge/Live_demo-open-b8892f?style=for-the-badge)](https://librarian-rag.vercel.app)
[![Watch the short video](https://img.shields.io/badge/Video-45_seconds-1f6feb?style=for-the-badge)](demo%20video/librarian-demo-short.mp4)
[![Watch the full tour](https://img.shields.io/badge/Video-full_tour-1f6feb?style=for-the-badge)](demo%20video/librarian-demo.mp4)
[![Technical docs](https://img.shields.io/badge/Docs-technical-2ea44f?style=for-the-badge)](librarian/README.md)
[![MIT license](https://img.shields.io/badge/License-MIT-f59e0b?style=for-the-badge)](LICENSE)

![Python](https://img.shields.io/badge/Python_3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector_search-ff6446)
![BM25](https://img.shields.io/badge/BM25-keyword_search-555555)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)
![Render](https://img.shields.io/badge/Render-API-000000?logo=render&logoColor=white)
![Vercel](https://img.shields.io/badge/Vercel-web_app-000000?logo=vercel&logoColor=white)

### Watch it work in 45 seconds

<a href="demo%20video/librarian-demo-short.mp4"><img src="docs/media/librarian-demo.gif" alt="45-second demo: a question is answered from the FastAPI docs, a second model checks each citation, an unanswerable question is declined, and test scores are shown" width="900"></a>

<sub>Click to open the <a href="demo%20video/librarian-demo-short.mp4">video in Full HD</a>, or see the <a href="demo%20video/librarian-demo.mp4">full tour</a>.</sub>

**[Try the live demo](https://librarian-rag.vercel.app)**: no sign-in needed. The free server sleeps when idle, so the first visit can take about a minute.

[What it does](#what-it-does) · [See it](#see-it) · [How it works](#how-it-works) · [Results](#measured-results) · [Tech stack](#tech-stack) · [Run it](#run-it-locally)

</div>

## The problem

AI models answer confidently even when they are wrong, and they haven't read your documents.
Retrieval-augmented generation (RAG) helps by searching first and answering from what it finds. Most
RAG systems stop there and trust the citations the model writes. Librarian checks them.

## What it does

| | |
|---|---|
| **Searches two ways** | Meaning search finds the right idea in different words. Keyword search finds exact names such as `status_code`. The two rankings are merged. |
| **Answers only from the documents** | The model sees only the best-matching passages and must cite them for its claims. |
| **Checks every citation** | A second model, normally from a different family, reads each cited passage and marks the claim supported or not. |
| **Says when it isn't sure** | A confidence score combines search agreement, supported citations and completeness. Below the threshold, the answer is flagged as unreliable. |
| **Shows its evidence** | Every source passage is visible, with its rank from each search. |
| **Reads several formats** | Markdown, text, HTML and PDF, with page numbers for PDF citations. |

## See it

| Every citation checked | Confidence you can inspect |
|---|---|
| <img src="docs/media/answer.jpg" alt="An answer about testing an endpoint, with five of five citations supported by the passages beside it"> | <img src="docs/media/confidence.jpg" alt="Confidence of 89%, split into search agreement, supported citations and completeness, with a note for each citation"> |
| **Honest when the answer isn't there** | **Start from an example or your own question** |
| <img src="docs/media/refusal.jpg" alt="Asked for an enterprise price that the documents don't mention, Librarian says there is no answer"> | <img src="docs/media/home.jpg" alt="Start page with the question box, search modes, index size and test scores"> |

## How it works

<img src="docs/media/how-it-works.svg" alt="A question is searched by meaning and by keywords, the rankings are merged, a model writes an answer from the best passages, a second model checks the citations, and the result is a cited answer or a low-confidence warning" width="100%">

## Measured results

From a [50-question test set](librarian/evals/golden_tasks), including 10 questions the documents can't answer:

<img src="docs/media/results.svg" alt="Declined when it couldn't answer 100% (target 100%), faithful to the sources 94.1% (target 90%), citations correct 90% (target 85%), right passages found 83.8% (target 85%, missed), answered well 80% (target 80%)" width="100%">

Four of five targets were met. Finding the right passages just missed its target.

This is one run, on 6 September 2026, of the local setup. The [full report](librarian/evals/reports/full-hybrid-heading.md)
lists every failed question. The hosted demo uses a smaller embedding model and no reranker, so its results will differ.

## Engineering highlights

- **Two indexes that can't drift apart.** Both are built from one SQLite passage store.
- **Rank fusion instead of score mixing.** Vector and keyword scores aren't comparable, so Reciprocal Rank Fusion merges positions.
- **Drafts are never mistaken for answers.** The text streams early, labelled as unchecked until its citations are verified.
- **Three ways to split documents.** By size, by heading or by topic, switchable with one setting.
- **Built for free model tiers.** Each role has fallback models, and evaluation runs can resume after a rate limit.
- **Safe to host publicly.** Uploads are off and requests are capped, which limits how much model quota visitors can use.

## Tech stack

| Area | Tools |
|---|---|
| Search | ChromaDB, BM25, Reciprocal Rank Fusion, optional cross-encoder reranker |
| Models | Gemini and Groq with fallback; Ollama, Gemini or in-process ONNX embeddings |
| Backend | Python 3.12, FastAPI, Pydantic, SQLite |
| Web app | HTML, CSS and JavaScript, with no build step |
| Hosting | Render (API), Vercel (web app) |
| Quality | pytest, strict mypy, Ruff, custom evaluation harness |

## Run it locally

You need [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com) and a free Groq or Gemini API key.

```bash
git clone https://github.com/yashchhaparwal/RAG-Pipeline-with-Hybrid-Search-Over-Internal-Docs.git librarian-project
cd librarian-project/librarian
cp .env.example .env                     # add your key
ollama pull nomic-embed-text
uv sync --dev
uv run python scripts/fetch_corpus.py    # downloads the FastAPI docs
uv run python scripts/seed.py            # builds the index; slow on a CPU
uv run python scripts/serve.py           # http://127.0.0.1:8000
```

Your own copy can also add documents from the web app. The optional reranker and deployment steps
are in the [technical README](librarian/README.md).

## Explore the project

| Read | For |
|---|---|
| [Plain-language explanation](librarian/docs/EXPLAINED.md) | A walkthrough that assumes no background |
| [Architecture](librarian/docs/Architecture.md) | The full system design |
| [Retrieval](librarian/librarian/retrieve) · [Citation checks](librarian/librarian/answer) · [Evaluations](librarian/evals) | The most interesting code |

## Current limits

- The public demo runs on free tiers, so it can be slow and will pause when the daily limit is reached.
- Right-passage recall is just below its target, and some answerable questions are flagged as low confidence.
- There is no login. Run it on your own computer, or add access control, before using private documents.

## Contributing

Issues and pull requests are welcome. Start with the [contributing guide](CONTRIBUTING.md).

Released under the [MIT License](LICENSE). The demo searches the [FastAPI documentation](https://github.com/fastapi/fastapi), also MIT licensed.

---

<div align="center">Built by <a href="https://github.com/yashchhaparwal">Yash Chhaparwal</a></div>
