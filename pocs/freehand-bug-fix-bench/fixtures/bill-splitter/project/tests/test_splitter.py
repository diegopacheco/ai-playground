import unittest
from decimal import Decimal

from splitter import split


class SplitTest(unittest.TestCase):
    def test_shares_always_sum_to_the_bill(self):
        for total in ["100.00", "10.01", "0.05", "999.99"]:
            for people in range(1, 8):
                self.assertEqual(sum(split(total, people)), Decimal(total), f"{total} / {people}")

    def test_first_people_pay_the_leftover_cents(self):
        self.assertEqual(split("100.00", 3), [Decimal("33.34"), Decimal("33.33"), Decimal("33.33")])

    def test_shares_differ_by_at_most_one_cent(self):
        shares = split("10.01", 4)
        self.assertLessEqual(max(shares) - min(shares), Decimal("0.01"))

    def test_rejects_zero_people(self):
        with self.assertRaises(ValueError):
            split("10.00", 0)


if __name__ == "__main__":
    unittest.main()
