import json
from datetime import datetime

from seatbook import log
from seatbook.asgi import Receive, Send
from seatbook.errors import AppError, Invalid

logger = log.get(__name__)


async def read_json(receive: Receive) -> dict[str, object]:
    body = b""
    more = True
    while more:
        message = await receive()
        chunk = message.get("body", b"")
        body += chunk if isinstance(chunk, bytes) else b""
        more = bool(message.get("more_body", False))
    if not body:
        return {}
    try:
        data = json.loads(body)
    except json.JSONDecodeError as e:
        raise Invalid("body is not valid JSON") from e
    if not isinstance(data, dict):
        raise Invalid("body must be a JSON object")
    return data


async def respond(send: Send, status: int, payload: object) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (log.HEADER.encode(), log.correlation_id().encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": json.dumps(payload, default=_encode).encode()})


def error_payload(exc: AppError) -> tuple[int, dict[str, object]]:
    logger.warning("request failed status=%s error=%s", exc.status, exc)
    return exc.status, {"error": str(exc)}


def _encode(value: object) -> object:
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"cannot encode {type(value).__name__}")
