import logging
import uuid
from contextvars import ContextVar
from dataclasses import dataclass

from seatbook.asgi import ASGIApp, Receive, Scope, Send, header, text

HEADER = "x-correlation-id"
USER_HEADER = "x-user-id"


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
        record.__dict__.update(
            correlation_id=ctx.correlation_id if ctx else "-",
            path=ctx.path if ctx else "-",
            user_id=ctx.user_id if ctx and ctx.user_id else "-",
            service=self._service,
        )
        return True


def setup(service: str) -> None:
    handler = logging.StreamHandler()
    handler.addFilter(_ContextFilter(service))
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s %(service)s %(correlation_id)s %(path)s %(user_id)s %(name)s %(message)s"
        )
    )
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)


def get(name: str) -> logging.Logger:
    return logging.getLogger(name)


def correlation_id() -> str:
    ctx = _current.get()
    return ctx.correlation_id if ctx else uuid.uuid4().hex


def correlation_middleware(app: ASGIApp) -> ASGIApp:
    async def wrapped(scope: Scope, receive: Receive, send: Send) -> None:
        cid = header(scope, HEADER) or uuid.uuid4().hex
        token = _current.set(RequestContext(cid, text(scope, "path"), header(scope, USER_HEADER)))
        try:
            await app(scope, receive, send)
        finally:
            _current.reset(token)

    return wrapped
