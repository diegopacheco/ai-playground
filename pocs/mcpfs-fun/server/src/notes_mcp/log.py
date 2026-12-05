import logging
import sys
from contextvars import ContextVar

_request_id: ContextVar[str] = ContextVar("request_id", default="-")


class _ContextFilter(logging.Filter):
    def __init__(self, service: str) -> None:
        super().__init__()
        self._service = service

    def filter(self, record: logging.LogRecord) -> bool:
        record.service = self._service
        record.request_id = _request_id.get()
        return True


def setup(service: str) -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.addFilter(_ContextFilter(service))
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(service)s %(request_id)s %(name)s %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler])


def get(name: str) -> logging.Logger:
    return logging.getLogger(name)


def bind_request(request_id: object) -> None:
    _request_id.set(str(request_id))
