from seatbook.domain.models import Seat, Tier
from seatbook.domain.pricing import quote


def test_total_is_the_sum_of_seat_prices_so_mixed_tiers_are_charged_correctly() -> None:
    seats = (Seat("A1", Tier.FLOOR, 8000), Seat("B1", Tier.BALCONY, 4500))
    assert quote(seats).total_cents == 12500
