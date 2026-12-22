import logging
import uuid
from contextvars import ContextVar, Token
from dataclasses import dataclass

HEADER = "x-correlation-id"
SERVICE = "ontology-gate"


@dataclass(frozen=True, slots=True)
class RequestContext:
    correlation_id: str
    path: str


_current: ContextVar[RequestContext | None] = ContextVar("request_context", default=None)


class _ContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        context = _current.get()
        record.correlation_id = context.correlation_id if context else "-"
        record.path = context.path if context else "-"
        record.user_id = "-"
        record.service = SERVICE
        return True


def setup() -> None:
    handler = logging.StreamHandler()
    handler.addFilter(_ContextFilter())
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s %(service)s %(correlation_id)s %(path)s %(user_id)s %(name)s %(message)s"
        )
    )
    logger = logging.getLogger("ontology_gate")
    logger.setLevel(logging.INFO)
    logger.handlers = [handler]
    logger.propagate = False


def get(name: str) -> logging.Logger:
    return logging.getLogger(name)


def enter(incoming: str | None, path: str) -> Token[RequestContext | None]:
    return _current.set(RequestContext(incoming or uuid.uuid4().hex, path))


def leave(token: Token[RequestContext | None]) -> None:
    _current.reset(token)
