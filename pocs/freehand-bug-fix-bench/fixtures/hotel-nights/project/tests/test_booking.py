import unittest
from datetime import date

from booking import Booking, nights, overlaps


def stay(start: int, end: int) -> Booking:
    return Booking(date(2026, 12, start), date(2026, 12, end))


class BookingTest(unittest.TestCase):
    def test_one_night_stay(self):
        self.assertEqual(nights(stay(10, 11)), 1)

    def test_week_stay(self):
        self.assertEqual(nights(stay(1, 8)), 7)

    def test_back_to_back_bookings_do_not_collide(self):
        self.assertFalse(overlaps(stay(10, 12), stay(12, 14)))
        self.assertFalse(overlaps(stay(12, 14), stay(10, 12)))

    def test_shared_night_collides(self):
        self.assertTrue(overlaps(stay(10, 13), stay(12, 14)))

    def test_stay_inside_another_collides(self):
        self.assertTrue(overlaps(stay(1, 20), stay(5, 6)))


if __name__ == "__main__":
    unittest.main()
