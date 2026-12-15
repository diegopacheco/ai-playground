from seatbook import log
from seatbook.clock import Clock
from seatbook.domain.models import Booking, BookingStatus, Event, EventSummary, Seat
from seatbook.domain.ports import BookingRepository, EventRepository
from seatbook.domain.pricing import quote
from seatbook.errors import Conflict, Invalid, NotFound
from seatbook.ids import Ids

logger = log.get(__name__)


class BookingService:
    def __init__(self, events: EventRepository, bookings: BookingRepository, clock: Clock, ids: Ids, fee_per_seat_cents: int) -> None:
        self._events = events
        self._bookings = bookings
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

    def book(self, event_id: str, customer: str, seat_ids: tuple[str, ...]) -> Booking:
        event = self.event(event_id)
        seats = self._seats(event, seat_ids)
        taken = self._taken(event_id) & set(seat_ids)
        if taken:
            raise Conflict(f"seats already taken: {', '.join(sorted(taken))}")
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
