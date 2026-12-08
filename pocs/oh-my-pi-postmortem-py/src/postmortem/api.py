import json
from pathlib import Path

from postmortem import log
from postmortem.agents import SPECS
from postmortem.config import Settings
from postmortem.errors import AppError, Invalid, NotFound
from postmortem.log import ASGIApp, Receive, Scope, Send
from postmortem.service import PostmortemService

logger = log.get(__name__)

INDEX = Path(__file__).parent / "static" / "index.html"
MAX_BODY_BYTES = 100_000

Response = tuple[int, str, bytes]


def json_response(status: int, body: object) -> Response:
    return status, "application/json", json.dumps(body).encode()


def to_response(exc: AppError) -> Response:
    logger.warning("request failed status=%s error=%s", exc.status, exc)
    return json_response(exc.status, {"error": str(exc)})


async def read_body(receive: Receive) -> bytes:
    chunks: list[bytes] = []
    size = 0
    while True:
        message = await receive()
        chunk = message.get("body", b"")
        size += len(chunk)
        if size > MAX_BODY_BYTES:
            raise Invalid("request body too large")
        chunks.append(chunk)
        if not message.get("more_body", False):
            return b"".join(chunks)


def parse_json(body: bytes) -> dict[str, object]:
    try:
        value = json.loads(body or b"{}")
    except json.JSONDecodeError as e:
        raise Invalid("body must be JSON") from e
    if not isinstance(value, dict):
        raise Invalid("body must be a JSON object")
    return value


async def send_response(send: Send, response: Response) -> None:
    status, content_type, body = response
    await send({"type": "http.response.start", "status": status, "headers": [(b"content-type", content_type.encode()), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


async def lifespan(receive: Receive, send: Send) -> None:
    while True:
        message = await receive()
        match message.get("type"):
            case "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            case "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return


def create_app(service: PostmortemService, settings: Settings) -> ASGIApp:
    index = INDEX.read_bytes()

    async def route(method: str, path: str, receive: Receive) -> Response:
        match (method, path):
            case ("GET", "/"):
                return 200, "text/html; charset=utf-8", index
            case ("GET", "/api/engine"):
                return json_response(200, {"engine": settings.engine.value})
            case ("GET", "/api/agents"):
                return json_response(200, [spec.to_json(settings) for spec in SPECS])
            case ("POST", "/api/runs"):
                payload = parse_json(await read_body(receive))
                return json_response(202, service.start(payload.get("incident")).to_json())
            case ("GET", p) if p.startswith("/api/runs/"):
                return json_response(200, service.get(p.removeprefix("/api/runs/")).to_json())
        raise NotFound(f"{method} {path} not found")

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await lifespan(receive, send)
            return
        try:
            response = await route(scope["method"], scope["path"], receive)
        except AppError as e:
            response = to_response(e)
        await send_response(send, response)

    return log.correlation_middleware(app)
