from datetime import UTC, datetime, timedelta

from seatbook.domain.booking import BookingService
from seatbook.domain.models import Event, Seat, Tier
from seatbook.repo.memory import InMemoryBookings, InMemoryEvents, InMemoryHolds

FEE = 250
START = datetime(2026, 9, 1, 12, 0, tzinfo=UTC)


class FixedClock:
    def __init__(self, at: datetime) -> None:
        self.at = at

    def now(self) -> datetime:
        return self.at

    def advance(self, delta: timedelta) -> None:
        self.at = self.at + delta


class SeqIds:
    def __init__(self) -> None:
        self._n = 0

    def next(self) -> str:
        self._n += 1
        return f"b{self._n}"


def concert(starts_at: datetime) -> Event:
    seats = tuple(Seat(f"A{n}", Tier.FLOOR, 8000) for n in range(1, 9)) + (Seat("B1", Tier.BALCONY, 4500),)
    return Event("concert", "Concert", starts_at, seats)


def service(clock: FixedClock) -> BookingService:
    return BookingService(InMemoryEvents((concert(START + timedelta(days=10)),)), InMemoryBookings(), InMemoryHolds(), clock, SeqIds(), FEE)
