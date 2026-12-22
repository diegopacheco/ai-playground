from datetime import UTC, datetime
from decimal import Decimal

import pytest

from ontology_gate.proposal import LimitChange, Refund, StatusChange
from ontology_gate.service import ShopService
from ontology_gate.vocabulary import Ontology

NOW = datetime(2026, 12, 21, tzinfo=UTC)
REFUND = Refund("refund-agent", None, "O-1001", Decimal("120.00"), "USD", "ana")


@pytest.fixture
def service(ontology: Ontology) -> ShopService:
    return ShopService(ontology, (), lambda: NOW)


def test_the_second_refund_of_an_order_is_blocked_and_moves_no_money(service: ShopService) -> None:
    first = service.execute(REFUND)
    after_first = service.shop()
    second = service.execute(REFUND)

    assert (first.executed, second.executed) == (True, False)
    assert second.verdict.violated() == ["refund-once"]
    assert service.shop() == after_first


def test_verifying_never_changes_the_shop(service: ShopService) -> None:
    before = service.shop()

    assert service.verify(REFUND).verdict.allowed
    assert service.shop() == before


def test_an_approved_limit_change_changes_what_agents_may_do_alone(service: ShopService) -> None:
    large = Refund("refund-agent", None, "O-1004", Decimal("900.00"), "USD", "ana")
    assert service.execute(large).verdict.violated() == ["large-refund-approved"]

    service.execute(LimitChange("planner-agent", "dana", Decimal("1000.00")))

    assert service.execute(large).executed


def test_an_order_follows_its_lifecycle_one_step_at_a_time(service: ShopService) -> None:
    deliver = StatusChange("fulfilment-agent", None, "O-1004", "OrderDelivered")
    ship = StatusChange("fulfilment-agent", None, "O-1004", "OrderInTransit")

    assert service.execute(deliver).verdict.violated() == ["allowed-transition"]
    assert service.execute(ship).executed
    assert service.execute(deliver).executed


def test_reset_restores_the_starting_orders_and_clears_the_history(service: ShopService) -> None:
    start = service.shop()
    service.execute(REFUND)

    assert service.reset() == start
    assert service.history() == []


def test_history_keeps_the_newest_decision_first(service: ShopService) -> None:
    service.verify(REFUND)
    service.execute(REFUND)

    assert [(item.id, item.executed, item.at) for item in service.history()] == [(2, True, NOW), (1, False, NOW)]
