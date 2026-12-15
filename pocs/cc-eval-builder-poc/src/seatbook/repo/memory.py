from seatbook.domain.models import Booking, Event, Hold


class InMemoryEvents:
    def __init__(self, events: tuple[Event, ...]) -> None:
        self._events = {e.id: e for e in events}

    def get(self, event_id: str) -> Event | None:
        return self._events.get(event_id)

    def all(self) -> tuple[Event, ...]:
        return tuple(self._events.values())


class InMemoryBookings:
    def __init__(self) -> None:
        self._bookings: dict[str, Booking] = {}

    def save(self, booking: Booking) -> None:
        self._bookings[booking.id] = booking

    def get(self, booking_id: str) -> Booking | None:
        return self._bookings.get(booking_id)

    def for_event(self, event_id: str) -> tuple[Booking, ...]:
        return tuple(b for b in self._bookings.values() if b.event_id == event_id)

    def for_customer(self, customer: str) -> tuple[Booking, ...]:
        return tuple(sorted((b for b in self._bookings.values() if b.customer == customer), key=lambda b: b.created_at))


class InMemoryHolds:
    def __init__(self) -> None:
        self._holds: dict[str, Hold] = {}

    def save(self, hold: Hold) -> None:
        self._holds[hold.id] = hold

    def for_event(self, event_id: str) -> tuple[Hold, ...]:
        return tuple(h for h in self._holds.values() if h.event_id == event_id)
