from datetime import timedelta

FULL_REFUND_NOTICE = timedelta(hours=48)
HALF_REFUND_NOTICE = timedelta(hours=24)


def refund_percent(notice: timedelta) -> int:
    if notice >= FULL_REFUND_NOTICE:
        return 100
    if notice >= HALF_REFUND_NOTICE:
        return 50
    return 0
