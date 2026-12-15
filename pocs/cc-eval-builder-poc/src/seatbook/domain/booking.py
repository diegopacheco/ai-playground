from dataclasses import replace
from datetime import timedelta

from seatbook import log
from seatbook.clock import Clock
from seatbook.domain.models import Booking, BookingStatus, Event, EventSummary, Hold, Seat
from seatbook.domain.ports import BookingRepository, EventRepository, HoldRepository
from seatbook.domain.pricing import quote
from seatbook.domain.refunds import refund_percent
from seatbook.errors import Conflict, Invalid, NotFound
from seatbook.ids import Ids

logger = log.get(__name__)

HOLD_TTL = timedelta(minutes=10)


class BookingService:
    def __init__(
        self,
        events: EventRepository,
        bookings: BookingRepository,
        holds: HoldRepository,
        clock: Clock,
        ids: Ids,
        fee_per_seat_cents: int,
    ) -> None:
        self._events = events
        self._bookings = bookings
        self._holds = holds
        self._clock = clock
        self._ids = ids
        self._fee_per_seat_cents = fee_per_seat_cents

    def event(self, event_id: str) -> Event:
        event = self._events.get(event_id)
        if event is None:
            raise NotFound(f"event {event_id} not found")
        return event

    def events(self) -> tuple[EventSummary, ...]:
        return tuple(
            EventSummary(e.id, e.name, e.starts_at, len(e.seats) - len(self._taken(e.id)))
            for e in sorted(self._events.all(), key=lambda e: e.starts_at)
        )

    def booking(self, booking_id: str) -> Booking:
        booking = self._bookings.get(booking_id)
        if booking is None:
            raise NotFound(f"booking {booking_id} not found")
        return booking

    def bookings_of(self, customer: str) -> tuple[Booking, ...]:
        return self._bookings.for_customer(customer)

    def book(self, event_id: str, customer: str, seat_ids: tuple[str, ...]) -> Booking:
        event = self.event(event_id)
        seats = self._seats(event, seat_ids)
        self._ensure_free(event_id, customer, seat_ids)
        price = quote(seats, self._fee_per_seat_cents)
        booking = Booking(
            id=self._ids.next(),
            event_id=event_id,
            customer=customer,
            seat_ids=seat_ids,
            total_cents=price.total_cents,
            status=BookingStatus.CONFIRMED,
            created_at=self._clock.now(),
        )
        self._bookings.save(booking)
        logger.info("booking created id=%s event=%s seats=%s", booking.id, event_id, len(seat_ids))
        return booking

    def cancel(self, booking_id: str, customer: str) -> Booking:
        booking = self.booking(booking_id)
        if booking.customer != customer:
            raise NotFound(f"booking {booking_id} not found")
        if booking.status is BookingStatus.CANCELLED:
            raise Conflict(f"booking {booking_id} is already cancelled")
        notice = self.event(booking.event_id).starts_at - self._clock.now()
        refund = booking.total_cents * refund_percent(notice) // 100
        cancelled = replace(booking, status=BookingStatus.CANCELLED, refund_cents=refund)
        self._bookings.save(cancelled)
        logger.info("booking cancelled id=%s refund_cents=%s", booking_id, refund)
        return cancelled

    def hold(self, event_id: str, customer: str, seat_ids: tuple[str, ...]) -> Hold:
        self._seats(self.event(event_id), seat_ids)
        self._ensure_free(event_id, customer, seat_ids)
        hold = Hold(self._ids.next(), event_id, customer, seat_ids, self._clock.now() + HOLD_TTL)
        self._holds.save(hold)
        logger.info("seats held id=%s event=%s seats=%s", hold.id, event_id, len(seat_ids))
        return hold

    def _ensure_free(self, event_id: str, customer: str, seat_ids: tuple[str, ...]) -> None:
        taken = (self._taken(event_id) | self._held_by_others(event_id, customer)) & set(seat_ids)
        if taken:
            raise Conflict(f"seats already taken: {', '.join(sorted(taken))}")

    def _seats(self, event: Event, seat_ids: tuple[str, ...]) -> tuple[Seat, ...]:
        if not seat_ids:
            raise Invalid("at least one seat is required")
        if len(set(seat_ids)) != len(seat_ids):
            raise Invalid("a seat appears more than once")
        found = {sid: event.seat(sid) for sid in seat_ids}
        missing = sorted(sid for sid, seat in found.items() if seat is None)
        if missing:
            raise NotFound(f"unknown seats: {', '.join(missing)}")
        return tuple(seat for seat in found.values() if seat is not None)

    def _taken(self, event_id: str) -> set[str]:
        return {
            sid
            for b in self._bookings.for_event(event_id)
            if b.status is BookingStatus.CONFIRMED
            for sid in b.seat_ids
        }

    def _held_by_others(self, event_id: str, customer: str) -> set[str]:
        now = self._clock.now()
        return {
            sid
            for h in self._holds.for_event(event_id)
            if h.customer != customer and h.is_active(now)
            for sid in h.seat_ids
        }
