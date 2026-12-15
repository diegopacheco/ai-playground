from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum


class Tier(StrEnum):
    FLOOR = "floor"
    BALCONY = "balcony"


class BookingStatus(StrEnum):
    CONFIRMED = "confirmed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class Seat:
    id: str
    tier: Tier
    price_cents: int


@dataclass(frozen=True, slots=True)
class Event:
    id: str
    name: str
    starts_at: datetime
    seats: tuple[Seat, ...]

    def seat(self, seat_id: str) -> Seat | None:
        return next((s for s in self.seats if s.id == seat_id), None)


@dataclass(frozen=True, slots=True)
class Quote:
    subtotal_cents: int
    fee_cents: int
    discount_cents: int
    total_cents: int


@dataclass(frozen=True, slots=True)
class Booking:
    id: str
    event_id: str
    customer: str
    seat_ids: tuple[str, ...]
    total_cents: int
    status: BookingStatus
    created_at: datetime
    refund_cents: int = 0


@dataclass(frozen=True, slots=True)
class EventSummary:
    id: str
    name: str
    starts_at: datetime
    seats_left: int


@dataclass(frozen=True, slots=True)
class Hold:
    id: str
    event_id: str
    customer: str
    seat_ids: tuple[str, ...]
    expires_at: datetime

    def is_active(self, now: datetime) -> bool:
        return now > self.expires_at
