from datetime import timedelta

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


def test_a_hold_lasts_ten_minutes_so_the_buyer_has_time_to_pay() -> None:
    hold = service(FixedClock(START)).hold("concert", "ana", ("A1",))
    assert hold.expires_at == START + timedelta(minutes=10)


def test_a_sold_seat_cannot_be_held() -> None:
    svc = service(FixedClock(START))
    svc.book("concert", "ana", ("A1",))
    with pytest.raises(Conflict):
        svc.hold("concert", "bob", ("A1",))


def test_the_holder_can_book_the_seats_they_hold() -> None:
    svc = service(FixedClock(START))
    svc.hold("concert", "ana", ("A1",))
    assert svc.book("concert", "ana", ("A1",)).seat_ids == ("A1",)


def test_a_customer_sees_only_their_own_bookings_oldest_first() -> None:
    clock = FixedClock(START)
    svc = service(clock)
    first = svc.book("concert", "ana", ("A1",))
    svc.book("concert", "bob", ("A2",))
    clock.advance(timedelta(minutes=1))
    second = svc.book("concert", "ana", ("A3",))
    assert [b.id for b in svc.bookings_of("ana")] == [first.id, second.id]


def test_cancelling_frees_the_seats_for_other_buyers() -> None:
    svc = service(FixedClock(START))
    booking = svc.book("concert", "ana", ("A1",))
    svc.cancel(booking.id, "ana")
    assert svc.book("concert", "bob", ("A1",)).customer == "bob"


def test_a_booking_cannot_be_cancelled_twice_so_it_is_not_refunded_twice() -> None:
    svc = service(FixedClock(START))
    booking = svc.book("concert", "ana", ("A1",))
    svc.cancel(booking.id, "ana")
    with pytest.raises(Conflict):
        svc.cancel(booking.id, "ana")


def test_only_the_buyer_can_cancel_a_booking() -> None:
    svc = service(FixedClock(START))
    booking = svc.book("concert", "ana", ("A1",))
    with pytest.raises(NotFound):
        svc.cancel(booking.id, "bob")


def test_another_buyer_cannot_book_a_seat_while_it_is_held() -> None:
    svc = service(FixedClock(START))
    svc.hold("concert", "ana", ("A1",))
    with pytest.raises(Conflict):
        svc.book("concert", "bob", ("A1",))


def test_a_held_seat_is_free_again_once_the_hold_expires() -> None:
    clock = FixedClock(START)
    svc = service(clock)
    svc.hold("concert", "ana", ("A1",))
    clock.advance(timedelta(minutes=11))
    assert svc.book("concert", "bob", ("A1",)).customer == "bob"


def test_refund_depends_on_notice_before_the_event_not_on_when_the_booking_was_made() -> None:
    clock = FixedClock(START)
    svc = service(clock)
    booking = svc.book("concert", "ana", ("A1",))
    clock.advance(timedelta(days=10) - timedelta(hours=1))
    assert svc.cancel(booking.id, "ana").refund_cents == 0


def test_cancelling_long_before_the_event_refunds_everything() -> None:
    svc = service(FixedClock(START))
    booking = svc.book("concert", "ana", ("A1",))
    assert svc.cancel(booking.id, "ana").refund_cents == booking.total_cents
