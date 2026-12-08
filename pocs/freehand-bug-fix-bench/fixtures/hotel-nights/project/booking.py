from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Booking:
    check_in: date
    check_out: date


def nights(booking: Booking) -> int:
    return (booking.check_out - booking.check_in).days + 1


def overlaps(a: Booking, b: Booking) -> bool:
    return a.check_in <= b.check_out and b.check_in <= a.check_out
