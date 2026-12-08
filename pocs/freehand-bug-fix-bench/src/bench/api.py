from collections.abc import Awaitable, Callable, MutableMapping
from dataclasses import asdict
from pathlib import Path
from typing import Any
import asyncio
import json
import re

from bench import log
from bench.domain import BenchEvent, Fixture, RunStatus
from bench.errors import AppError, Invalid, NotFound
from bench.runs import RunStore
from bench.service import BenchService

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]

logger = log.get(__name__)
EVENTS = re.compile(r"^/api/runs/([a-f0-9]+)/events$")


def fixture_json(f: Fixture) -> dict[str, str]:
    return {"id": f.id, "title": f.title, "description": f.description, "bug": f.bug, "task": f.task}


def event_json(e: BenchEvent) -> dict[str, str]:
    return {k: str(v) for k, v in asdict(e).items()}


async def respond(send: Send, status: int, body: bytes, content_type: str) -> None:
    await send({"type": "http.response.start", "status": status, "headers": [
        (b"content-type", content_type.encode()), (log.HEADER.encode(), log.correlation_id().encode()),
    ]})
    await send({"type": "http.response.body", "body": body})


async def respond_json(send: Send, status: int, value: object) -> None:
    await respond(send, status, json.dumps(value).encode(), "application/json")


async def read_body(receive: Receive) -> dict[str, object]:
    chunks = b""
    while True:
        message = await receive()
        chunks += message.get("body", b"")
        if not message.get("more_body"):
            break
    try:
        value = json.loads(chunks or b"{}")
    except json.JSONDecodeError as e:
        raise Invalid("body is not JSON") from e
    if not isinstance(value, dict):
        raise Invalid("body must be a JSON object")
    return value


class App:
    def __init__(self, service: BenchService, store: RunStore, web_dir: Path) -> None:
        self._service = service
        self._store = store
        self._web_dir = web_dir

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return
        headers = dict(scope.get("headers", []))
        incoming = headers.get(log.HEADER.encode())
        token = log.begin(incoming.decode() if incoming else None, scope["path"])
        try:
            await self._route(scope["method"], scope["path"], receive, send)
        except AppError as e:
            logger.warning("request failed status=%s error=%s", e.status, e)
            await respond_json(send, e.status, {"error": str(e)})
        finally:
            log.end(token)

    async def _route(self, method: str, path: str, receive: Receive, send: Send) -> None:
        match (method, path):
            case ("GET", "/"):
                await respond(send, 200, (self._web_dir / "index.html").read_bytes(), "text/html; charset=utf-8")
            case ("GET", "/api/health"):
                await respond_json(send, 200, {"status": "up"})
            case ("GET", "/api/fixtures"):
                await respond_json(send, 200, [fixture_json(f) for f in self._service.fixtures()])
            case ("POST", "/api/runs"):
                body = await read_body(receive)
                fixture_id = body.get("fixture")
                if not isinstance(fixture_id, str) or not fixture_id:
                    raise Invalid("fixture is required")
                run = self._service.start(fixture_id)
                logger.info("run started run=%s fixture=%s", run.id, fixture_id)
                await respond_json(send, 201, {"id": run.id, "fixture": run.fixture_id})
            case ("GET", _) if (m := EVENTS.match(path)):
                await self._stream(m.group(1), send)
            case _:
                raise NotFound(f"no route {method} {path}")

    async def _stream(self, run_id: str, send: Send) -> None:
        self._store.get(run_id)
        await send({"type": "http.response.start", "status": 200, "headers": [
            (b"content-type", b"text/event-stream"), (b"cache-control", b"no-cache"),
        ]})
        index = 0
        while True:
            events, status = self._store.since(run_id, index)
            for event in events:
                data = json.dumps(event_json(event))
                await send({"type": "http.response.body", "body": f"data: {data}\n\n".encode(), "more_body": True})
            index += len(events)
            if status != RunStatus.RUNNING and not events:
                break
            await asyncio.sleep(0.2)
        await send({"type": "http.response.body", "body": b""})
