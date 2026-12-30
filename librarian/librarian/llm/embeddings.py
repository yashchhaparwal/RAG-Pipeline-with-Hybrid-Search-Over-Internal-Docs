"""Embeddings via any OpenAI-compatible endpoint (Ollama locally, Gemini as the configured
alternative), or a small ONNX model in this process where neither is practical. One embedder =
one vector space = one Chroma collection; there is deliberately no silent fallback between
models (Rules.md §3)."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError

from librarian.config import Settings
from librarian.errors import NonRetryableError, RetryableError

_BATCH = 64
ONNX_MODEL = "Xenova/bge-small-en-v1.5"  # 8-bit bge-small, about 34 MB
_SLUG = re.compile(r"[^a-zA-Z0-9._-]+")


def _space_id(provider_id: str, model: str) -> str:
    return _SLUG.sub("-", f"{provider_id}-{model}").strip("-").lower()


class SpaceEmbedder(Protocol):
    """An embedder that names its vector space, so an index can never mix two models."""

    @property
    def space_id(self) -> str: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAICompatEmbedder:
    """Satisfies the `Embedder` protocol used by chunkers, dedup, and dense retrieval."""

    def __init__(
        self,
        *,
        provider_id: str,
        model: str,
        base_url: str,
        api_key: str = "",
        timeout_s: float = 120.0,
    ) -> None:
        self.provider_id = provider_id
        self.model = model
        self._client = OpenAI(
            base_url=base_url, api_key=api_key or "not-needed", timeout=timeout_s, max_retries=0
        )

    @property
    def space_id(self) -> str:
        """Names the vector space, e.g. ``ollama-nomic-embed-text`` — the collection suffix."""
        return _space_id(self.provider_id, self.model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        label = f"{self.provider_id}/{self.model}"
        out: list[list[float]] = []
        for i in range(0, len(texts), _BATCH):
            batch = texts[i : i + _BATCH]
            try:
                resp = self._client.embeddings.create(model=self.model, input=batch)
            except (APITimeoutError, APIConnectionError) as e:
                raise RetryableError(f"{label}: {type(e).__name__}: {e}") from e
            except RateLimitError as e:
                raise RetryableError(f"{label}: rate limited: {e}") from e
            except APIStatusError as e:
                kind = RetryableError if e.status_code >= 500 else NonRetryableError
                raise kind(f"{label}: HTTP {e.status_code}: {e}") from e
            # Gemini leaves out an index of 0, which the client reads as None.
            ordered = sorted(resp.data, key=lambda d: d.index or 0)
            out.extend([list(d.embedding) for d in ordered])
        if len(out) != len(texts):
            raise RetryableError(f"{label}: got {len(out)} vectors for {len(texts)} texts")
        return out


@lru_cache(maxsize=1)
def _load_onnx(model: str, cache_dir: Path, threads: int) -> Any:
    """Loaded once and shared: an ingest builds a second embedder, and memory is tight."""
    try:
        from fastembed import TextEmbedding  # optional dependency
        from fastembed.common.model_description import ModelSource, PoolingType
    except ImportError as e:
        raise NonRetryableError(
            "EMBEDDING_PROVIDER=onnx needs fastembed: uv sync --group onnx"
        ) from e
    if model == ONNX_MODEL:  # not in fastembed's own list, whose build of it is 5x slower
        TextEmbedding.add_custom_model(
            model=ONNX_MODEL,
            pooling=PoolingType.CLS,
            normalization=True,
            sources=ModelSource(hf=ONNX_MODEL),
            dim=384,
            model_file="onnx/model_quantized.onnx",
        )
    return TextEmbedding(model, cache_dir=str(cache_dir), threads=threads)


class OnnxEmbedder:
    """Runs a small model in this process: no server, key or quota. Used by the public demo."""

    def __init__(self, model: str, cache_dir: Path, threads: int) -> None:
        self.space_id = _space_id("onnx", model)
        self._model = _load_onnx(model, cache_dir, threads)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in v] for v in self._model.embed(texts, batch_size=8)]


def build_embedder(settings: Settings) -> SpaceEmbedder:
    if settings.embedding_provider == "onnx":
        return OnnxEmbedder(
            settings.embedding_model, settings.embedding_cache_dir, settings.embedding_threads
        )
    if settings.embedding_provider == "ollama":
        return OpenAICompatEmbedder(
            provider_id="ollama",
            model=settings.embedding_model,
            base_url=settings.ollama_base_url,
        )
    if settings.embedding_provider == "gemini":
        if not settings.gemini_api_key:
            raise NonRetryableError("EMBEDDING_PROVIDER=gemini but GEMINI_API_KEY is not set")
        return OpenAICompatEmbedder(
            provider_id="gemini",
            model=settings.embedding_model,
            base_url=settings.gemini_base_url,
            api_key=settings.gemini_api_key,
        )
    raise NonRetryableError(f"Unknown EMBEDDING_PROVIDER: {settings.embedding_provider!r}")
