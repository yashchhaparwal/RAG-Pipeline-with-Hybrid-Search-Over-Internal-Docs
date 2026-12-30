"""HTTP routes → `LibrarianService`, plus the static web UI. No auth: locally, the Host check and
the non-simple upload content type keep other websites from driving it. A public server sets
`READ_ONLY` and the request limits, which protect the model quota."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import Response

from apps.api.service import BadUploadError, LibrarianService, NameTakenError, ReadOnlyError
from librarian.config import Settings, get_settings
from librarian.errors import LibrarianError, RetryableError
from librarian.index.indexer import IngestReport
from librarian.retrieve.retriever import Mode
from librarian.types import Answer, SearchHit

log = logging.getLogger(__name__)
WEB_DIR = Path(__file__).resolve().parents[1] / "web"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000, pattern=r"\S")
    mode: Mode = "hybrid"


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000, pattern=r"\S")
    k: int = Field(default=5, ge=1, le=20)
    mode: Mode = "hybrid"


class RequestLimit:
    """Caps model-backed requests over all visitors. Per-visitor limits would rest on a
    forwarded address, which a caller can fake. In memory: a restart resets it."""

    def __init__(self, per_minute: int, per_day: int) -> None:
        self._limits = [(60, per_minute), (86_400, per_day)]
        self._times: deque[float] = deque()
        self._lock = threading.Lock()

    def __call__(self) -> None:
        now = time.monotonic()
        with self._lock:
            while self._times and now - self._times[0] >= 86_400:
                self._times.popleft()
            for window, limit in self._limits:
                if limit and sum(now - t < window for t in self._times) >= limit:
                    wait = "in a minute" if window == 60 else "tomorrow"
                    raise HTTPException(429, f"The demo has reached its limit. Try again {wait}.")
            if any(limit for _, limit in self._limits):
                self._times.append(now)


class WebFiles(StaticFiles):
    """Makes browsers revalidate, so an edited script is never served stale from cache."""

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def _warm(service: LibrarianService) -> None:
    try:
        service.warm()
    except Exception:  # thread boundary: log it; the first request will raise it to the user
        log.exception("warm-up failed")


def create_app(
    service: LibrarianService | None = None, settings: Settings | None = None
) -> FastAPI:
    settings = settings or get_settings()
    svc = service or LibrarianService(settings)
    limited = [
        Depends(RequestLimit(settings.max_requests_per_minute, settings.max_requests_per_day))
    ]

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        threading.Thread(target=_warm, args=(svc,), daemon=True).start()
        yield

    app = FastAPI(title="Librarian", lifespan=lifespan)
    hosts = ["localhost", "127.0.0.1", "testserver"]
    if settings.render_external_hostname:
        hosts.append(settings.render_external_hostname)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

    @app.exception_handler(LibrarianError)
    async def on_error(_: Request, exc: LibrarianError) -> JSONResponse:
        code = 502
        if isinstance(exc, RetryableError):
            code = 503
        elif isinstance(exc, ReadOnlyError):
            code = 403
        elif isinstance(exc, NameTakenError):
            code = 409
        elif isinstance(exc, BadUploadError):
            code = 422
        return JSONResponse({"detail": str(exc)}, status_code=code)

    @app.get("/v1/status")
    def status() -> dict[str, Any]:
        return svc.status()

    @app.post("/v1/ask", dependencies=limited)
    def ask(body: AskRequest) -> Answer:
        return svc.ask(body.question.strip(), body.mode)

    @app.post("/v1/ask/stream", dependencies=limited)
    def ask_stream(body: AskRequest) -> StreamingResponse:
        """One JSON Answer per line: the draft as soon as it is written (`pending`), then the
        checked answer. A refusal is final at once, so it is the only line."""
        draft = svc.draft(body.question.strip(), body.mode)  # errors here get a real status

        def lines() -> Iterator[str]:
            yield draft.model_dump_json() + "\n"
            if draft.pending:
                yield svc.check(draft).model_dump_json() + "\n"

        return StreamingResponse(
            lines(),
            media_type="application/x-ndjson",
            # a proxy that buffers would deliver the draft together with the checked answer
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/search", dependencies=limited)
    def search(body: SearchRequest) -> list[SearchHit]:
        return svc.search(body.query.strip(), body.k, body.mode)

    @app.get("/v1/documents")
    def documents() -> list[dict[str, object]]:
        return svc.documents()

    @app.post("/v1/ingest")
    async def ingest(
        request: Request, filename: Annotated[str, Query(min_length=1, max_length=150)]
    ) -> IngestReport:
        """The raw file is the request body (`Content-Type: application/octet-stream`)."""
        if request.headers.get("content-type") != "application/octet-stream":
            raise HTTPException(415, "Send the file as application/octet-stream.")
        svc.require_uploads()  # before reading up to 20 MB
        data = bytearray()
        async for part in request.stream():
            data += part
            if len(data) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "The file is larger than 20 MB.")
        return await run_in_threadpool(svc.ingest, filename, bytes(data))

    @app.get("/v1/evals/latest")
    def latest_eval() -> dict[str, Any]:
        return svc.latest_eval()

    app.mount("/", WebFiles(directory=WEB_DIR, html=True), name="web")
    return app
