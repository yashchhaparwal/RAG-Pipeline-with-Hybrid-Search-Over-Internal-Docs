"""Phase 5: the HTTP layer over a real store and index, with fake models (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import apps.api.service as service_module
import librarian.answer.pipeline as pipeline_module
from apps.api.main import create_app
from apps.api.service import LibrarianService
from librarian.config import Settings
from librarian.errors import RetryableError
from librarian.index.store import ChunkStore
from tests.test_answer import ScriptedChat
from tests.test_retrieve import HashEmbedder

RAW = {"Content-Type": "application/octet-stream"}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        chroma_path=tmp_path / "chroma",
        store_path=tmp_path / "chunks.db",
        corpus_dir=tmp_path / "corpus",
        reranker="none",
    )
    embedder = HashEmbedder()
    embedder.space_id = "fake"  # type: ignore[attr-defined]
    chats = {
        "generator": ["Use the zebra flag [1]."] * 3,
        "judge": ['{"pairs": [{"index": 0, "supported": true}], "completeness": 5}'] * 3,
    }
    for module in (service_module, pipeline_module):
        monkeypatch.setattr(module, "build_embedder", lambda _: embedder)
    monkeypatch.setattr(
        pipeline_module, "build_chat", lambda _, role: ScriptedChat(list(chats[role]))
    )
    return TestClient(create_app(LibrarianService(settings)))


def upload(client: TestClient, name: str, body: bytes) -> int:
    r = client.post("/v1/ingest", params={"filename": name}, content=body, headers=RAW)
    return r.status_code


def test_uploaded_document_is_searchable_and_answerable(client: TestClient) -> None:
    assert client.post("/v1/search", json={"query": "zebra"}).json() == []  # index loaded empty
    assert upload(client, "guide.md", b"# Guide\n\nUse the zebra flag to start.") == 200
    hits = client.post("/v1/search", json={"query": "zebra flag"}).json()
    assert "zebra" in hits[0]["text"]
    answer = client.post("/v1/ask", json={"question": "Which flag?"}).json()
    assert answer["refusal"] is False
    assert answer["citations"][0]["supported"] is True
    assert client.get("/v1/status").json()["documents"] == 1


def test_stream_sends_the_draft_then_the_checked_answer(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def ask() -> list[dict[str, object]]:
        r = client.post("/v1/ask/stream", json={"question": "Which flag?"})
        assert r.status_code == 200
        return [json.loads(line) for line in r.text.splitlines()]

    (nothing,) = ask()  # empty index: a refusal is final, so there is no second line
    assert (nothing["pending"], nothing["refusal"]) == (False, True)

    upload(client, "guide.md", b"# Guide\n\nUse the zebra flag to start.")
    draft, final = ask()
    assert (draft["pending"], draft["refusal"]) == (True, True)
    assert (final["pending"], final["refusal"]) == (False, False)
    assert draft["text"] == final["text"]

    def down(*_: object) -> None:
        raise RetryableError("ollama is down")

    monkeypatch.setattr(LibrarianService, "draft", down)
    failed = client.post("/v1/ask/stream", json={"question": "hi"})
    assert (failed.status_code, failed.json()["detail"]) == (503, "ollama is down")


def test_bad_uploads_are_rejected_and_leave_nothing(client: TestClient, tmp_path: Path) -> None:
    assert upload(client, "tool.exe", b"x") == 422
    assert upload(client, "blank.md", b"  ") == 422
    assert upload(client, "broken.pdf", b"not a pdf") == 422
    assert not [p for p in tmp_path.glob("corpus/**/*") if p.is_file()]
    assert client.get("/v1/documents").json() == []


def test_upload_stays_in_uploads_and_never_overwrites(client: TestClient, tmp_path: Path) -> None:
    assert upload(client, "..\\../escape.md", b"# One\n\nfirst") == 200
    assert upload(client, "escape.md", b"# Two\n\nsecond") == 409
    assert (tmp_path / "corpus/uploads/escape.md").read_bytes() == b"# One\n\nfirst"
    assert not (tmp_path / "escape.md").exists()


def test_other_sites_cannot_drive_the_api(client: TestClient) -> None:
    simple = client.post(
        "/v1/ingest?filename=a.md", content=b"x", headers={"Content-Type": "text/plain"}
    )
    assert simple.status_code == 415
    assert client.get("/v1/status", headers={"Host": "evil.example"}).status_code == 400


def test_validation_and_transient_errors(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert client.post("/v1/ask", json={"question": "   "}).status_code == 422

    def down(*_: object) -> None:
        raise RetryableError("ollama is down")

    monkeypatch.setattr(LibrarianService, "ask", down)
    failed = client.post("/v1/ask", json={"question": "hi"})
    assert (failed.status_code, failed.json()["detail"]) == (503, "ollama is down")


def public_client(client: TestClient, monkeypatch: pytest.MonkeyPatch, **limits: int) -> TestClient:
    """The same fake service behind the settings a public server uses."""
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        read_only=True,
        render_external_hostname="demo.onrender.com",
        **limits,  # type: ignore[arg-type]
    )
    monkeypatch.setattr(service_module, "ChunkStore", lambda _: ChunkStore())
    monkeypatch.setattr(LibrarianService, "search", lambda *_: [])
    return TestClient(create_app(settings=settings))


def test_public_server_refuses_uploads_and_unknown_hosts(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    public = public_client(client, monkeypatch)
    assert upload(public, "guide.md", b"# Guide") == 403
    assert public.get("/v1/status").json()["read_only"] is True
    assert public.get("/v1/status", headers={"Host": "demo.onrender.com"}).status_code == 200
    assert public.get("/v1/status", headers={"Host": "evil.example"}).status_code == 400


@pytest.mark.parametrize("limit", ["max_requests_per_minute", "max_requests_per_day"])
def test_public_server_caps_model_requests(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    public = public_client(client, monkeypatch, **{limit: 2})
    codes = [public.post("/v1/search", json={"query": "zebra"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    assert public.get("/v1/status").status_code == 200  # costs nothing, so never capped


def test_web_ui_is_served(client: TestClient) -> None:
    assert "Librarian" in client.get("/").text
    script = client.get("/app.js")
    assert (script.status_code, script.headers["cache-control"]) == (200, "no-cache")


def test_latest_eval_has_a_target_for_each_gated_metric(client: TestClient) -> None:
    body = client.get("/v1/evals/latest").json()
    assert body["markdown"].startswith("# Eval report")
    assert set(body["targets"]) <= set(body["metrics"])
