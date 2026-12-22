import asyncio
import json
from collections.abc import Awaitable, Callable, MutableMapping
from dataclasses import fields, is_dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any

from ontology_gate import log
from ontology_gate.errors import AppError, InvalidRequest, MethodNotAllowed, NotFound
from ontology_gate.proposal import LimitChange, Refund, StatusChange, parse
from ontology_gate.service import ShopService

type Message = MutableMapping[str, Any]
type Receive = Callable[[], Awaitable[Message]]
type Send = Callable[[Message], Awaitable[None]]
type App = Callable[[Message, Receive, Send], Awaitable[None]]
type Handler = Callable[[bytes], object]

logger = log.get(__name__)
_MAX_BODY = 10_000
_KINDS = {Refund: "refund", StatusChange: "change_status", LimitChange: "change_limit"}


def create(service: ShopService) -> App:
    routes: dict[tuple[str, str], Handler] = {
        ("GET", "/api/health"): lambda _: {"status": "up"},
        ("GET", "/api/ontology"): lambda _: service.catalog(),
        ("GET", "/api/lint"): lambda _: service.lint(),
        ("GET", "/api/shop"): lambda _: service.shop(),
        ("GET", "/api/scenarios"): lambda _: service.scenarios(),
        ("POST", "/api/scenarios/run"): lambda _: service.run_scenarios(),
        ("GET", "/api/decisions"): lambda _: service.history(),
        ("POST", "/api/actions/verify"): lambda body: service.verify(parse(_json(body))),
        ("POST", "/api/actions/execute"): lambda body: service.execute(parse(_json(body))),
        ("POST", "/api/reset"): lambda _: service.reset(),
    }

    async def app(scope: Message, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return
        incoming = dict(scope["headers"]).get(log.HEADER.encode())
        token = log.enter(incoming.decode("latin-1") if incoming else None, scope["path"])
        try:
            status, payload = await _respond(routes, scope, receive)
            await _send(send, status, payload)
        finally:
            log.leave(token)

    return app


def encode(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        body = {field.name: encode(getattr(value, field.name)) for field in fields(value)}
        kind = _KINDS.get(type(value))
        return {"kind": kind, **body} if kind else body
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [encode(item) for item in value]
    if isinstance(value, Decimal):
        return f"{value:.2f}"
    if isinstance(value, datetime):
        return value.isoformat()
    return value


async def _respond(routes: dict[tuple[str, str], Handler], scope: Message, receive: Receive) -> tuple[int, object]:
    try:
        handler = _route(routes, scope["method"], scope["path"])
        body = await _read(receive)
        return 200, encode(await asyncio.to_thread(handler, body))
    except AppError as error:
        logger.warning("request failed status=%s error=%s", error.status, error)
        return error.status, {"error": str(error)}


def _route(routes: dict[tuple[str, str], Handler], method: str, path: str) -> Handler:
    handler = routes.get((method, path))
    if handler:
        return handler
    if any(known == path for _, known in routes):
        raise MethodNotAllowed(f"{method} is not allowed on {path}")
    raise NotFound(f"no route for {path}")


async def _read(receive: Receive) -> bytes:
    body = b""
    more = True
    while more:
        message = await receive()
        body += message.get("body", b"")
        more = message.get("more_body", False)
        if len(body) > _MAX_BODY:
            raise InvalidRequest(f"the body is larger than {_MAX_BODY} bytes")
    return body


def _json(body: bytes) -> object:
    try:
        return json.loads(body)
    except ValueError as error:
        raise InvalidRequest("the body is not valid JSON") from error


async def _send(send: Send, status: int, payload: object) -> None:
    headers = [(b"content-type", b"application/json"), (b"x-content-type-options", b"nosniff")]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": json.dumps(payload).encode()})
