import logging
import uuid
from collections.abc import Awaitable, Callable, MutableMapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

HEADER = "x-correlation-id"

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class RequestContext:
    correlation_id: str
    path: str
    user_id: str | None = None


_current: ContextVar[RequestContext | None] = ContextVar("request_context", default=None)


class _ContextFilter(logging.Filter):
    def __init__(self, service: str) -> None:
        super().__init__()
        self._service = service

    def filter(self, record: logging.LogRecord) -> bool:
        ctx = _current.get()
        record.correlation_id = ctx.correlation_id if ctx else "-"
        record.path = ctx.path if ctx else "-"
        record.user_id = ctx.user_id if ctx and ctx.user_id else "-"
        record.service = self._service
        return True


def setup(service: str) -> None:
    handler = logging.StreamHandler()
    handler.addFilter(_ContextFilter(service))
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(service)s %(correlation_id)s %(path)s %(user_id)s %(name)s %(message)s"
    ))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)


def get(name: str) -> logging.Logger:
    return logging.getLogger(name)


def correlation_id() -> str:
    ctx = _current.get()
    return ctx.correlation_id if ctx else uuid.uuid4().hex


def correlation_middleware(app: ASGIApp) -> ASGIApp:
    async def wrapped(scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await app(scope, receive, send)
            return
        headers = dict(scope.get("headers", []))
        incoming = headers.get(HEADER.encode())
        cid = incoming.decode() if incoming else uuid.uuid4().hex
        token = _current.set(RequestContext(correlation_id=cid, path=scope.get("path", "")))

        async def send_with_header(message: Message) -> None:
            if message.get("type") == "http.response.start":
                message["headers"] = [*message.get("headers", []), (HEADER.encode(), cid.encode())]
            await send(message)

        try:
            await app(scope, receive, send_with_header)
        finally:
            _current.reset(token)
    return wrapped
