from dataclasses import asdict

from seatbook.api.http import error_payload, read_json, respond
from seatbook.api.validate import customer, seat_ids
from seatbook.asgi import Receive, Scope, Send, text
from seatbook.domain.booking import BookingService
from seatbook.errors import AppError, NotFound


class Api:
    def __init__(self, service: BookingService) -> None:
        self._service = service

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        match scope.get("type"):
            case "lifespan":
                await _lifespan(receive, send)
            case "http":
                try:
                    status, payload = await self._route(text(scope, "method"), text(scope, "path"), receive)
                except AppError as exc:
                    status, payload = error_payload(exc)
                await respond(send, status, payload)

    async def _route(self, method: str, path: str, receive: Receive) -> tuple[int, object]:
        parts = tuple(p for p in path.split("/") if p)
        match method, parts:
            case "GET", ("health",):
                return 200, {"status": "up"}
            case "GET", ("events",):
                return 200, [asdict(e) for e in self._service.events()]
            case "GET", ("events", event_id):
                return 200, asdict(self._service.event(event_id))
            case "POST", ("events", event_id, "bookings"):
                body = await read_json(receive)
                return 201, asdict(self._service.book(event_id, customer(body), seat_ids(body)))
            case "POST", ("events", event_id, "holds"):
                body = await read_json(receive)
                return 201, asdict(self._service.hold(event_id, customer(body), seat_ids(body)))
            case "GET", ("customers", name, "bookings"):
                return 200, [asdict(b) for b in self._service.bookings_of(name)]
            case "POST", ("bookings", booking_id, "cancel"):
                body = await read_json(receive)
                return 200, asdict(self._service.cancel(booking_id, customer(body)))
            case "GET", ("bookings", booking_id):
                return 200, asdict(self._service.booking(booking_id))
        raise NotFound(f"no route for {method} {path}")


async def _lifespan(receive: Receive, send: Send) -> None:
    while True:
        message = await receive()
        match message.get("type"):
            case "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            case "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
