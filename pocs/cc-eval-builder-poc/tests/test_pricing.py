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
