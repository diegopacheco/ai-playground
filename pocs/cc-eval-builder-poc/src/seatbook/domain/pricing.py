from seatbook.domain.models import Quote, Seat


def quote(seats: tuple[Seat, ...]) -> Quote:
    subtotal = sum(s.price_cents for s in seats)
    return Quote(subtotal_cents=subtotal, total_cents=subtotal)
