from seatbook.domain.models import Seat, Tier
from seatbook.domain.pricing import quote


def test_total_is_the_sum_of_seat_prices_so_mixed_tiers_are_charged_correctly() -> None:
    seats = (Seat("A1", Tier.FLOOR, 8000), Seat("B1", Tier.BALCONY, 4500))
    assert quote(seats, 0).total_cents == 12500


def test_service_fee_is_charged_per_seat_on_top_of_the_seats() -> None:
    seats = (Seat("A1", Tier.FLOOR, 8000), Seat("B1", Tier.BALCONY, 4500))
    result = quote(seats, 250)
    assert result.fee_cents == 500
    assert result.total_cents == 13000


def test_large_groups_get_ten_percent_off_the_seats_but_not_off_the_fee() -> None:
    seats = tuple(Seat(f"A{n}", Tier.FLOOR, 8000) for n in range(1, 7))
    result = quote(seats, 250)
    assert result.discount_cents == 4800
    assert result.total_cents == 48000 + 1500 - 4800


def test_small_groups_pay_full_price() -> None:
    seats = (Seat("A1", Tier.FLOOR, 8000), Seat("A2", Tier.FLOOR, 8000))
    assert quote(seats, 250).discount_cents == 0


def test_exactly_five_seats_already_count_as_a_group() -> None:
    seats = tuple(Seat(f"A{n}", Tier.FLOOR, 8000) for n in range(1, 6))
    assert quote(seats, 250).discount_cents == 4000
