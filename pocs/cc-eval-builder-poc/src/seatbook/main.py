import os
from datetime import datetime, timedelta

from seatbook import log
from seatbook.api.app import Api
from seatbook.asgi import ASGIApp
from seatbook.clock import SystemClock
from seatbook.config import Settings
from seatbook.domain.booking import BookingService
from seatbook.domain.models import Event, Seat, Tier
from seatbook.ids import UuidIds
from seatbook.repo.memory import InMemoryBookings, InMemoryEvents, InMemoryHolds


def seed(now: datetime) -> tuple[Event, ...]:
    floor = tuple(Seat(f"A{n}", Tier.FLOOR, 8000) for n in range(1, 11))
    balcony = tuple(Seat(f"B{n}", Tier.BALCONY, 4500) for n in range(1, 11))
    return (
        Event("night-concert", "Night Concert", now + timedelta(days=30), floor + balcony),
        Event("jazz-matinee", "Jazz Matinee", now + timedelta(days=3), balcony),
    )


def create_app() -> ASGIApp:
    settings = Settings.from_env(os.environ)
    log.setup(settings.service)
    clock = SystemClock()
    service = BookingService(InMemoryEvents(seed(clock.now())), InMemoryBookings(), InMemoryHolds(), clock, UuidIds(), settings.service_fee_cents)
    return log.correlation_middleware(Api(service))
