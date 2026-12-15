import asyncio
import json

from seatbook.api.app import Api
from seatbook.asgi import Message
from tests.fakes import START, FixedClock, service


def call(api: Api, method: str, path: str, body: object = None) -> tuple[int, object]:
    sent: list[Message] = []
    payload = json.dumps(body).encode() if body is not None else b""

    async def receive() -> Message:
        return {"type": "http.request", "body": payload, "more_body": False}

    async def send(message: Message) -> None:
        sent.append(message)

    asyncio.run(api({"type": "http", "method": method, "path": path, "headers": []}, receive, send))
    status, raw = sent[0]["status"], sent[1]["body"]
    assert isinstance(status, int) and isinstance(raw, bytes)
    return status, json.loads(raw)


def test_booking_over_http_returns_201_and_the_booking() -> None:
    status, body = call(Api(service(FixedClock(START))), "POST", "/events/concert/bookings", {"customer": "ana", "seats": ["A1"]})
    assert status == 201
    assert isinstance(body, dict) and body["seat_ids"] == ["A1"] and body["status"] == "confirmed"


def test_double_booking_over_http_is_a_409_so_clients_can_pick_other_seats() -> None:
    api = Api(service(FixedClock(START)))
    call(api, "POST", "/events/concert/bookings", {"customer": "ana", "seats": ["A1"]})
    status, _ = call(api, "POST", "/events/concert/bookings", {"customer": "bob", "seats": ["A1"]})
    assert status == 409


def test_bad_input_is_a_400_not_a_500() -> None:
    status, _ = call(Api(service(FixedClock(START))), "POST", "/events/concert/bookings", {"customer": "", "seats": ["A1"]})
    assert status == 400


def test_unknown_route_is_a_404() -> None:
    status, _ = call(Api(service(FixedClock(START))), "GET", "/nope")
    assert status == 404


def test_event_list_over_http_includes_seats_left() -> None:
    status, body = call(Api(service(FixedClock(START))), "GET", "/events")
    assert status == 200
    assert isinstance(body, list) and body[0]["seats_left"] == 9
