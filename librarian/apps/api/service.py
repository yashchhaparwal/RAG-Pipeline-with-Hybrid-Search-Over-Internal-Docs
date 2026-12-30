"""What the routes call. Owns the loaded pipeline; holds no retrieval logic (Rules.md §1)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from evals.metrics import TARGETS
from librarian.answer.confidence import WEIGHT_COMPLETENESS, WEIGHT_COVERAGE, WEIGHT_RETRIEVAL
from librarian.answer.pipeline import AnswerPipeline, build_pipeline, build_retriever
from librarian.config import Settings
from librarian.errors import LibrarianError
from librarian.index.dense import DenseIndex, build_client
from librarian.index.indexer import Indexer, IngestReport
from librarian.index.store import ChunkStore
from librarian.ingest.loader import load_path, supported
from librarian.llm.embeddings import build_embedder
from librarian.retrieve.rerank import NoReranker, Reranker, build_reranker
from librarian.retrieve.retriever import Mode, Retriever
from librarian.types import Answer, Document, SearchHit, Strategy

REPORTS_DIR = Path(__file__).resolve().parents[2] / "evals" / "reports"


class BadUploadError(LibrarianError):
    """The file cannot be ingested as sent."""


class ReadOnlyError(LibrarianError):
    """Uploads are turned off on this server."""


class NameTakenError(LibrarianError):
    """A document with this name was already uploaded."""


def _try_load(path: Path) -> tuple[Document | None, str]:
    """Returns the message, not the exception: its traceback keeps a broken PDF open, and
    Windows cannot delete an open file."""
    try:
        return load_path(path), ""
    except (RuntimeError, ValueError) as e:
        return None, str(e)


class LibrarianService:
    """One lock serialises model work: the chat clients record `last_used` on themselves, so
    concurrent asks would mislabel each other. Fine for a single-user local app."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._reranker: Reranker | None = None
        self._retriever: Retriever | None = None
        self._pipeline: AnswerPipeline | None = None

    def _load(self) -> tuple[Retriever, AnswerPipeline]:
        if self._reranker is None:
            self._reranker = build_reranker(self._settings)
        if self._retriever is None or self._pipeline is None:
            self._retriever = build_retriever(self._settings, reranker=self._reranker)
            self._pipeline = build_pipeline(self._settings, retriever=self._retriever)
        return self._retriever, self._pipeline

    def warm(self) -> None:
        with self._lock:
            self._load()

    def ask(self, question: str, mode: Mode) -> Answer:
        with self._lock:
            return self._load()[1].ask(question, mode=mode)

    # Two steps, each taking the lock itself: a browser that leaves between them cannot
    # leave it locked.
    def draft(self, question: str, mode: Mode) -> Answer:
        with self._lock:
            return self._load()[1].draft(question, mode=mode)

    def check(self, draft: Answer) -> Answer:
        with self._lock:
            return self._load()[1].check(draft)

    def search(self, query: str, k: int, mode: Mode) -> list[SearchHit]:
        with self._lock:
            return self._load()[0].search(query, k=k, mode=mode)

    def ingest(self, filename: str, data: bytes) -> IngestReport:
        self.require_uploads()
        name = Path(filename.replace("\\", "/")).name
        if not name or name.startswith(".") or any(c in '<>:"|?*' or ord(c) < 32 for c in name):
            raise BadUploadError("That file name can't be used. Rename the file and try again.")
        if not supported(Path(name)):
            raise BadUploadError("Unsupported file type. Use Markdown, text, HTML or PDF.")
        s = self._settings
        target = s.corpus_dir / "uploads" / name
        with self._lock:
            if target.exists():
                raise NameTakenError(f"{name} is already uploaded. Rename the file to add it.")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            store: ChunkStore | None = None
            try:
                doc, problem = _try_load(target)
                if doc is None:
                    raise BadUploadError(f"{name} could not be read: {problem}")
                if not doc.text.strip():
                    raise BadUploadError(f"{name} contains no readable text.")
                strategy = Strategy(s.chunk_strategy)
                embedder = build_embedder(s)
                store = ChunkStore(s.store_path)
                dense = DenseIndex(
                    build_client(s), space_id=embedder.space_id, strategy=strategy.value
                )
                report = Indexer(
                    store, dense, embedder, dedup_threshold=s.dedup_threshold
                ).ingest(doc, strategy=strategy, size=s.chunk_size, overlap=s.chunk_overlap)
            except BaseException:
                target.unlink(missing_ok=True)  # so the same file can be retried
                raise
            finally:
                if store is not None:
                    store.close()
            self._retriever = self._pipeline = None  # BM25 is rebuilt from the store on load
            return report

    def require_uploads(self) -> None:
        if self._settings.read_only:
            raise ReadOnlyError("Uploads are turned off in the public demo.")

    def documents(self) -> list[dict[str, object]]:
        store = ChunkStore(self._settings.store_path)
        try:
            return store.documents()
        finally:
            store.close()

    def status(self) -> dict[str, Any]:
        store = ChunkStore(self._settings.store_path)
        try:
            counts = store.counts()
        finally:
            store.close()
        reranker = self._reranker
        return {
            **counts,
            "ready": self._pipeline is not None,
            "read_only": self._settings.read_only,
            "reranker": None if reranker is None else not isinstance(reranker, NoReranker),
            "threshold": self._settings.answer_confidence_threshold,
            "weights": {
                "retrieval": WEIGHT_RETRIEVAL,
                "citation_coverage": WEIGHT_COVERAGE,
                "completeness": WEIGHT_COMPLETENESS,
            },
        }

    def latest_eval(self) -> dict[str, Any]:
        latest = REPORTS_DIR / "latest.json"
        if not latest.is_file():
            return {"metrics": None, "targets": TARGETS, "markdown": None}
        data = json.loads(latest.read_text(encoding="utf-8"))
        report = REPORTS_DIR / f"{Path(str(data['run_id'])).name}.md"
        return {
            "metrics": data["metrics"],
            "targets": TARGETS,
            "markdown": report.read_text(encoding="utf-8") if report.is_file() else None,
        }
