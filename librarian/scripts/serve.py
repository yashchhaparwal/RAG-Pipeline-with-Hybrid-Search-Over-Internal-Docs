"""Start the API and web UI, on this computer only unless --host says otherwise.

Usage:  uv run python scripts/serve.py [--port 8000] [--host 127.0.0.1]
A public host has no login: set READ_ONLY and the MAX_REQUESTS_* limits first.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import uvicorn

from apps.api.main import create_app


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
