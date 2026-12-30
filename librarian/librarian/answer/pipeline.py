"""ask(): retrieve → generate → verify → decide (Architecture.md §3). The one entry point the
API, dashboard and evals call for a full answer; Foreman's `search_docs` stops at retrieval."""

from __future__ import annotations

import time

from librarian.answer.confidence import build_confidence
from librarian.answer.generate import generate, is_refusal
from librarian.answer.verify import extract_citations, normalize_citation_brackets, verify
from librarian.config import Settings
from librarian.errors import RetryableError
from librarian.index.dense import DenseIndex, build_client
from librarian.index.sparse import SparseIndex
from librarian.index.store import ChunkStore
from librarian.llm.embeddings import build_embedder
from librarian.llm.providers import Chat, build_chat
from librarian.retrieve.rerank import Reranker, build_reranker
from librarian.retrieve.retriever import Mode, Retriever
from librarian.types import Answer, Confidence


class AnswerPipeline:
    def __init__(
        self,
        retriever: Retriever,
        generator: Chat,
        judge: Chat,
        *,
        context_k: int = 5,
        max_tokens: int = 1200,
        threshold: float = 0.55,
    ) -> None:
        self._retriever = retriever
        self._generator = generator
        self._judge = judge
        self._context_k = context_k
        self._max_tokens = max_tokens
        self._threshold = threshold

    def ask(self, question: str, *, mode: Mode = "hybrid") -> Answer:
        return self.check(self.draft(question, mode=mode))

    def draft(self, question: str, *, mode: Mode = "hybrid") -> Answer:
        """Retrieve and generate. ``pending`` is set when `check` still has to decide."""
        started = time.perf_counter()
        hits = self._retriever.search(question, k=self._context_k, mode=mode)
        if not hits:
            return Answer(
                question=question,
                text="NOT IN CORPUS\nRetrieval returned nothing for this question — "
                "the index may be empty or the topic entirely absent.",
                refusal=True,
                confidence=Confidence(),
                elapsed_s=round(time.perf_counter() - started, 2),
            )
        try:
            text = generate(
                self._generator, question, hits, max_tokens=self._max_tokens
            )
        except RetryableError:
            return Answer(
                question=question,
                text="NOT IN CORPUS\nEvery model in the generator chain is unavailable "
                "right now; retrieval found candidate passages (attached) but no answer "
                "was written. Try again shortly.",
                refusal=True,
                hits=hits,
                confidence=Confidence(),
                elapsed_s=round(time.perf_counter() - started, 2),
            )
        text = normalize_citation_brackets(text)  # displayed text must match parsed [n]
        generator_used = self._generator.last_used

        if is_refusal(text):
            return Answer(
                question=question,
                text=text,
                refusal=True,
                hits=hits,
                generator=generator_used,
                confidence=build_confidence(hits, [], 3),
                elapsed_s=round(time.perf_counter() - started, 2),
            )

        return Answer(
            question=question,
            text=text,
            refusal=True,  # until `check` says otherwise
            pending=True,
            citations=extract_citations(text, hits),
            hits=hits,
            generator=generator_used,
            elapsed_s=round(time.perf_counter() - started, 2),
        )

    def check(self, draft: Answer) -> Answer:
        """Verify a pending draft's citations and decide; anything else is already final."""
        if not draft.pending:
            return draft
        started = time.perf_counter()
        citations, completeness = verify(
            self._judge, draft.question, draft.text, draft.hits, draft.citations
        )
        confidence = build_confidence(draft.hits, citations, completeness)
        return draft.model_copy(
            update={
                "pending": False,
                "refusal": confidence.composite < self._threshold,
                "citations": citations,
                "confidence": confidence,
                "judge": self._judge.last_used,
                "elapsed_s": round(draft.elapsed_s + time.perf_counter() - started, 2),
            }
        )


def build_retriever(
    settings: Settings, *, strategy: str | None = None, reranker: Reranker | None = None
) -> Retriever:
    """Wire retrieval alone (what `/v1/search` needs). Pass ``reranker`` to reuse a loaded one:
    the BM25 index must be rebuilt after an ingest, the cross-encoder must not be."""
    from librarian.types import Strategy

    active = Strategy(strategy or settings.chunk_strategy)
    embedder = build_embedder(settings)
    store = ChunkStore(settings.store_path)
    return Retriever(
        store,
        DenseIndex(build_client(settings), space_id=embedder.space_id, strategy=active.value),
        SparseIndex(store.all_chunks(active)),
        embedder,
        reranker or build_reranker(settings),
        dense_k=settings.dense_k,
        sparse_k=settings.sparse_k,
        fuse_keep=settings.fuse_keep,
        rrf_k=settings.rrf_k,
        weight_dense=settings.weight_dense,
        weight_sparse=settings.weight_sparse,
        rerank_blend=settings.rerank_blend,
    )


def build_pipeline(
    settings: Settings, *, strategy: str | None = None, retriever: Retriever | None = None
) -> AnswerPipeline:
    """Wire the whole stack from settings — used by scripts, the API, and the eval runner.

    ``strategy`` picks which chunking strategy's index view to search (the bake-off compares
    them); default is CHUNK_STRATEGY from settings.
    """
    return AnswerPipeline(
        retriever or build_retriever(settings, strategy=strategy),
        build_chat(settings, "generator"),
        build_chat(settings, "judge"),
        context_k=settings.answer_context_k,
        max_tokens=settings.answer_max_tokens,
        threshold=settings.answer_confidence_threshold,
    )
