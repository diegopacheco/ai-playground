from datetime import timedelta

from seatbook.domain.refunds import refund_percent


def test_two_days_notice_or_more_gets_everything_back() -> None:
    assert refund_percent(timedelta(hours=48)) == 100


def test_one_to_two_days_notice_gets_half_back() -> None:
    assert refund_percent(timedelta(hours=24)) == 50
    assert refund_percent(timedelta(hours=47)) == 50


def test_less_than_a_day_notice_gets_nothing_back() -> None:
    assert refund_percent(timedelta(hours=23)) == 0
