import asyncio
import json

from bench.api import App
from bench.config import ROOT
from tests.fakes import EditingHarness, RecordingReviewer, service


def call(app, method, path, body=b""):
    sent = []

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(app({"type": "http", "method": method, "path": path, "headers": [(b"x-correlation-id", b"c1")]}, receive, send))
    start = sent[0]
    payload = b"".join(m.get("body", b"") for m in sent[1:])
    return start["status"], dict(start["headers"]), payload


def app(tmp_path):
    bench, store = service(EditingHarness({}), RecordingReviewer(), tmp_path)
    return App(bench, store, ROOT / "web")


def test_fixtures_are_listed_for_the_ui(tmp_path):
    status, headers, body = call(app(tmp_path), "GET", "/api/fixtures")
    assert status == 200 and headers[b"x-correlation-id"] == b"c1"
    assert {f["id"] for f in json.loads(body)} == {"bill-splitter", "hotel-nights", "lru-cache"}


def test_unknown_fixture_is_404_and_missing_fixture_is_400(tmp_path):
    assert call(app(tmp_path), "POST", "/api/runs", b'{"fixture": "nope"}')[0] == 404
    assert call(app(tmp_path), "POST", "/api/runs", b"{}")[0] == 400


def test_events_of_unknown_run_are_404(tmp_path):
    assert call(app(tmp_path), "GET", "/api/runs/abc123/events")[0] == 404


def test_index_page_is_served(tmp_path):
    status, _, body = call(app(tmp_path), "GET", "/")
    assert status == 200 and b"Freehand" in body
