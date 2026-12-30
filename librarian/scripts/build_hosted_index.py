"""Build the ready-made index that the public server ships with.

The free host cannot run Ollama, and embedding everything there would take too long. So the
passages already in the local store are embedded here with the model the host uses. The result
goes on the `hosted-index` branch, never on `main` (Rules.md §5).

Usage:  EMBEDDING_PROVIDER=onnx EMBEDDING_MODEL=Xenova/bge-small-en-v1.5 EMBEDDING_THREADS=4 \\
            uv run python scripts/build_hosted_index.py
Re-running resumes: passages that already have a vector are skipped.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chromadb

from librarian.config import get_settings
from librarian.index.dense import DenseIndex
from librarian.index.store import ChunkStore
from librarian.llm.embeddings import build_embedder
from librarian.types import Strategy

BATCH = 32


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
        dense.add(batch, embedder.embed([c.text for c in batch]))
        print(f"  {len(done) + i + len(batch)}/{len(chunks)}", flush=True)
    print(f"'{dense.collection_name}' has {dense.count()} of {len(chunks)} passages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
