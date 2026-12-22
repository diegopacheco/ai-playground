from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from rdflib import RDF, RDFS, Graph

from ontology_gate import scenarios, vocabulary
from ontology_gate.config import PROJECT_ROOT
from ontology_gate.errors import NothingChecked
from ontology_gate.gate import Gate, InferredType
from ontology_gate.proposal import LimitChange, Refund, StatusChange
from ontology_gate.scenarios import Scenario
from ontology_gate.vocabulary import PROV, RULE, SHOP, Ontology, prefix_of

SCENARIOS = scenarios.load(PROJECT_ROOT / "ontology" / "scenarios.json")
BLOCKED = [scenario for scenario in SCENARIOS if scenario.violates]
ONTOLOGY = vocabulary.load(PROJECT_ROOT / "ontology")
GATE = Gate(ONTOLOGY.terms, ONTOLOGY.rules)


def refund(
    amount: str,
    order: str = "O-1001",
    recipient: str = "ana",
    proposer: str = "refund-agent",
    approver: str | None = None,
) -> Refund:
    return Refund(proposer, approver, order, Decimal(amount), "USD", recipient)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda scenario: scenario.id)
def test_each_scenario_breaks_exactly_the_rules_it_names(scenario: Scenario) -> None:
    verdict = GATE.check(ONTOLOGY.orders, scenario.proposal)

    assert tuple(verdict.violated()) == scenario.violates
    assert verdict.allowed is (scenario.violates == ())


@pytest.mark.parametrize("scenario", BLOCKED, ids=lambda scenario: scenario.id)
def test_removing_a_rule_lets_its_scenario_through_so_no_rule_is_decoration(scenario: Scenario) -> None:
    without = Graph() + ONTOLOGY.rules
    without.remove((RULE[scenario.violates[0]], None, None))

    assert Gate(ONTOLOGY.terms, without).check(ONTOLOGY.orders, scenario.proposal).allowed


def test_every_rule_has_a_scenario_that_breaks_it() -> None:
    rules = {
        str(rule).removeprefix(str(RULE))
        for rule in ONTOLOGY.rules.subjects(RDF.type, None)
        if prefix_of(rule) == "rule"
    }

    assert rules == {rule for scenario in SCENARIOS for rule in scenario.violates}


def test_a_paid_order_is_inferred_because_the_data_only_states_the_invoice_payment() -> None:
    verdict = GATE.check(ONTOLOGY.orders, refund("120.00"))

    assert InferredType("data:O-1001", "shop:PaidOrder") in verdict.inferred
    assert InferredType("data:invoice-O-1001", "shop:PaidInvoice") in verdict.inferred


def test_an_unpaid_order_is_never_inferred_as_paid() -> None:
    verdict = GATE.check(ONTOLOGY.orders, refund("60.00", order="O-1003", recipient="carla"))

    assert InferredType("data:O-1003", "shop:PaidOrder") not in verdict.inferred


def test_a_schema_org_trade_rule_reaches_refunds_through_the_class_hierarchy() -> None:
    verdict = GATE.check(ONTOLOGY.orders, refund("120.00"))

    assert "positive-price" in [result.rule for result in verdict.rules]


def test_a_customer_cannot_approve_because_only_staff_are_prov_persons() -> None:
    verdict = GATE.check(ONTOLOGY.orders, LimitChange("planner-agent", "ana", Decimal("10000.00")))

    assert verdict.violated() == ["limit-change-approved"]


def test_a_person_cannot_approve_their_own_proposal() -> None:
    verdict = GATE.check(ONTOLOGY.orders, LimitChange("dana", "dana", Decimal("10000.00")))

    assert verdict.violated() == ["limit-change-approved"]


def test_a_range_axiom_would_let_a_ghost_approve_which_is_why_the_ontology_has_none() -> None:
    ghost = LimitChange("planner-agent", "ghost", Decimal("10000.00"))
    laundered = Graph() + ONTOLOGY.terms
    laundered.add((SHOP.approvedBy, RDFS.range, PROV.Person))

    assert not GATE.check(ONTOLOGY.orders, ghost).allowed
    assert Gate(laundered, ONTOLOGY.rules).check(ONTOLOGY.orders, ghost).allowed


def test_all_broken_rules_are_reported_so_an_agent_can_fix_them_in_one_try() -> None:
    verdict = GATE.check(ONTOLOGY.orders, refund("81.00", order="O-1002", recipient="refund-agent"))

    assert verdict.violated() == ["refund-once", "refund-to-customer", "within-total"]


def test_the_same_proposal_always_gets_the_same_verdict() -> None:
    proposal = refund("900.00", order="O-1002", recipient="ana", proposer="ghost")
    first = GATE.check(ONTOLOGY.orders, proposal)
    fresh = vocabulary.load(PROJECT_ROOT / "ontology")

    assert [GATE.check(ONTOLOGY.orders, proposal) for _ in range(3)] == [first] * 3
    assert Gate(fresh.terms, fresh.rules).check(fresh.orders, proposal) == first


def test_a_proposal_no_rule_covers_is_an_error_and_never_an_approval() -> None:
    with pytest.raises(NothingChecked):
        Gate(ONTOLOGY.terms, Graph()).check(ONTOLOGY.orders, refund("120.00"))


def test_a_status_with_url_characters_cannot_point_at_another_vocabulary(ontology: Ontology) -> None:
    verdict = GATE.check(ontology.orders, StatusChange("fulfilment-agent", None, "O-1004", "../ns#OrderInTransit"))

    assert verdict.violated() == ["known-status"]


@settings(max_examples=40, deadline=None)
@given(cents=st.integers(min_value=-1_000, max_value=100_000), approver=st.sampled_from([None, "dana", "refund-agent"]))
def test_a_refund_passes_only_inside_the_total_and_above_the_limit_only_with_dana(
    cents: int, approver: str | None
) -> None:
    amount = Decimal(cents) / 100
    proposal = Refund("refund-agent", approver, "O-1004", amount, "USD", "ana")

    allowed = GATE.check(ONTOLOGY.orders, proposal).allowed

    assert allowed is (0 < cents <= 90_000 and (cents <= 50_000 or approver == "dana"))
