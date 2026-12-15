from seatbook.domain.models import Quote, Seat

GROUP_MIN_SEATS = 5
GROUP_DISCOUNT_PERCENT = 10


def group_discount(subtotal_cents: int, seat_count: int) -> int:
    if seat_count >= GROUP_MIN_SEATS:
        return subtotal_cents * GROUP_DISCOUNT_PERCENT // 100
    return 0


def quote(seats: tuple[Seat, ...], fee_per_seat_cents: int) -> Quote:
    subtotal = sum(s.price_cents for s in seats)
    fee = fee_per_seat_cents * len(seats)
    discount = group_discount(subtotal, len(seats))
    return Quote(subtotal_cents=subtotal, fee_cents=fee, discount_cents=discount, total_cents=subtotal + fee - discount)
