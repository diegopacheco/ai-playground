from seatbook.errors import Invalid


def customer(body: dict[str, object]) -> str:
    value = body.get("customer")
    if not isinstance(value, str) or not value.strip():
        raise Invalid("customer is required")
    return value.strip()


def seat_ids(body: dict[str, object]) -> tuple[str, ...]:
    value = body.get("seats")
    if not isinstance(value, list) or not all(isinstance(s, str) for s in value):
        raise Invalid("seats must be a list of seat ids")
    return tuple(value)
