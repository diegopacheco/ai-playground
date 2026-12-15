import pytest

from seatbook.errors import Conflict, Invalid, NotFound
from tests.fakes import START, FixedClock, service


def test_a_seat_can_be_sold_only_once() -> None:
    svc = service(FixedClock(START))
    svc.book("concert", "ana", ("A1", "A2"))
    with pytest.raises(Conflict):
        svc.book("concert", "bob", ("A2",))


def test_booking_charges_the_seat_prices_plus_the_fee_per_seat() -> None:
    booking = service(FixedClock(START)).book("concert", "ana", ("A1", "B1"))
    assert booking.total_cents == 12500 + 2 * 250


def test_unknown_seats_are_rejected_instead_of_silently_dropped() -> None:
    with pytest.raises(NotFound):
        service(FixedClock(START)).book("concert", "ana", ("A1", "Z9"))


def test_the_same_seat_twice_in_one_booking_is_rejected() -> None:
    with pytest.raises(Invalid):
        service(FixedClock(START)).book("concert", "ana", ("A1", "A1"))


def test_event_list_shows_seats_left_so_buyers_see_what_is_still_free() -> None:
    svc = service(FixedClock(START))
    svc.book("concert", "ana", ("A1", "A2"))
    assert [e.seats_left for e in svc.events()] == [7]
