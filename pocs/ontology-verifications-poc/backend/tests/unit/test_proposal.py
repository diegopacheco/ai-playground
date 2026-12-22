from decimal import Decimal

import pytest

from ontology_gate.errors import InvalidRequest
from ontology_gate.proposal import Refund, StatusChange, parse

REFUND = {
    "kind": "refund",
    "proposer": "refund-agent",
    "approver": None,
    "order": "O-1001",
    "amount": "120.00",
    "currency": "USD",
    "recipient": "ana",
}


def test_money_is_exact_so_a_cent_is_never_lost() -> None:
    assert parse(REFUND) == Refund("refund-agent", None, "O-1001", Decimal("120.00"), "USD", "ana")


def test_an_invented_status_is_well_typed_so_the_ontology_has_to_catch_it() -> None:
    raw = {"kind": "change_status", "proposer": "planner-agent", "order": "O-1004", "status": "probably shipped"}

    assert parse(raw) == StatusChange("planner-agent", None, "O-1004", "probably shipped")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"kind": "teleport"}, "kind must be one of"),
        ({"amount": 120.0}, "amount must be a string"),
        ({"amount": "NaN"}, "amount has the wrong format"),
        ({"amount": "1.005"}, "amount has the wrong format"),
        ({"order": "O-1> <x"}, "order has the wrong format"),
        ({"approver": "a b"}, "approver has the wrong format"),
        ({"currency": "usd"}, "currency has the wrong format"),
    ],
    ids=["unknown-kind", "float-money", "nan", "third-decimal", "iri-injection", "approver-space", "currency-case"],
)
def test_malformed_input_stops_before_the_ontology(change: dict[str, object], message: str) -> None:
    with pytest.raises(InvalidRequest, match=message):
        parse(REFUND | change)


@pytest.mark.parametrize("status", ["", "   ", "x" * 61], ids=["empty", "blank", "too-long"])
def test_a_status_needs_text_of_a_sane_length(status: str) -> None:
    with pytest.raises(InvalidRequest, match="status must have"):
        parse({"kind": "change_status", "proposer": "a", "order": "O-1", "status": status})


def test_a_proposal_that_is_not_an_object_is_refused() -> None:
    with pytest.raises(InvalidRequest, match="JSON object"):
        parse(["refund"])
