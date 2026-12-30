"""Build the ready-made index that the public server ships with.

The free host cannot run Ollama, so the passages already in the local store are embedded again
with the hosted model set by EMBEDDING_*. The result goes on the `hosted-index` branch, which
the host downloads when it builds; it never goes on `main` (Rules.md §5).

Usage:  EMBEDDING_PROVIDER=gemini EMBEDDING_MODEL=gemini-embedding-2 EMBEDDING_DIMENSIONS=768 \
            uv run python scripts/build_hosted_index.py
Re-running resumes: passages that already have a vector are skipped.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chromadb

from librarian.config import get_settings
from librarian.errors import RetryableError
from librarian.index.dense import DenseIndex
from librarian.index.store import ChunkStore
from librarian.llm.embeddings import OpenAICompatEmbedder, build_embedder
from librarian.types import Strategy

BATCH = 25
MAX_WAITS = 30


def embed(embedder: OpenAICompatEmbedder, texts: list[str]) -> list[list[float]]:
    for attempt in range(1, MAX_WAITS + 1):
        try:
            return embedder.embed(texts)
        except RetryableError as e:  # free tiers allow only so many tokens a minute
            print(f"  waiting ({attempt}/{MAX_WAITS}): {str(e)[:160]}", flush=True)
            time.sleep(20)
    raise RetryableError("gave up; run the same command again to resume")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/hosted-index"))
    args = ap.parse_args()

    settings = get_settings()
    embedder = build_embedder(settings)
    strategy = Strategy(settings.chunk_strategy)
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(settings.store_path, args.out / "chunks.db")
    store = ChunkStore(args.out / "chunks.db")
    chunks = store.all_chunks(strategy)
    store.close()

    client = chromadb.PersistentClient(path=str(args.out / "chroma"))
    dense = DenseIndex(client, space_id=embedder.space_id, strategy=strategy.value)
    done = set(client.get_collection(dense.collection_name).get(include=[])["ids"])
    todo = [c for c in chunks if c.chunk_id not in done]
    for i in range(0, len(todo), BATCH):
        batch = todo[i : i + BATCH]
        dense.add(batch, embed(embedder, [c.text for c in batch]))
        print(f"  {len(done) + i + len(batch)}/{len(chunks)}", flush=True)
    print(f"'{dense.collection_name}' has {dense.count()} of {len(chunks)} passages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
