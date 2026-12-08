from decimal import Decimal, ROUND_DOWN


def split(total: str, people: int) -> list[Decimal]:
    if people <= 0:
        raise ValueError("people must be positive")
    amount = Decimal(total)
    share = (amount / people).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
    return [share for _ in range(people)]
