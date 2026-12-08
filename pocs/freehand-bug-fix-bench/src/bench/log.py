from contextvars import ContextVar, Token
from dataclasses import dataclass
import logging
import uuid

HEADER = "x-correlation-id"
SERVICE = "freehand-bug-fix-bench"


@dataclass(frozen=True, slots=True)
class RequestContext:
    correlation_id: str
    path: str
    user_id: str | None = None


_current: ContextVar[RequestContext | None] = ContextVar("request_context", default=None)


class _ContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        ctx = _current.get()
        record.correlation_id = ctx.correlation_id if ctx else "-"
        record.path = ctx.path if ctx else "-"
        record.user_id = ctx.user_id if ctx and ctx.user_id else "-"
        record.service = SERVICE
        return True


def setup() -> None:
    handler = logging.StreamHandler()
    handler.addFilter(_ContextFilter())
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(service)s %(correlation_id)s %(path)s %(user_id)s %(name)s %(message)s"
    ))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)


def get(name: str) -> logging.Logger:
    return logging.getLogger(name)


def begin(correlation_id: str | None, path: str) -> Token[RequestContext | None]:
    return _current.set(RequestContext(correlation_id=correlation_id or uuid.uuid4().hex, path=path))


def end(token: Token[RequestContext | None]) -> None:
    _current.reset(token)


def correlation_id() -> str:
    ctx = _current.get()
    return ctx.correlation_id if ctx else "-"
