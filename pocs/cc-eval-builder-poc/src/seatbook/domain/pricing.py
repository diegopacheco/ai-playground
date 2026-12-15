from seatbook.domain.models import Quote, Seat


def quote(seats: tuple[Seat, ...], fee_per_seat_cents: int) -> Quote:
    subtotal = sum(s.price_cents for s in seats)
    fee = fee_per_seat_cents * len(seats)
    return Quote(subtotal_cents=subtotal, fee_cents=fee, total_cents=subtotal + fee)
