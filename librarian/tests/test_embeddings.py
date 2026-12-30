"""The embedding client's handling of provider quirks (no network)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from librarian.llm.embeddings import OpenAICompatEmbedder


def test_vectors_follow_the_input_order_when_index_zero_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder = OpenAICompatEmbedder(provider_id="gemini", model="m", base_url="http://x")

    def create(**_: Any) -> SimpleNamespace:
        rows = [(2, [2.0]), (None, [0.0]), (1, [1.0])]
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=v) for i, v in rows])

    monkeypatch.setattr(embedder._client.embeddings, "create", create)
    assert embedder.embed(["a", "b", "c"]) == [[0.0], [1.0], [2.0]]
