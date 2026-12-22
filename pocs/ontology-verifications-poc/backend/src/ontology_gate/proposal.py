import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum

from ontology_gate.errors import InvalidRequest

_ID = re.compile(r"[A-Za-z0-9-]{1,40}")
_MONEY = re.compile(r"-?[0-9]{1,9}(\.[0-9]{1,2})?")
_CURRENCY = re.compile(r"[A-Z]{3}")
_MAX_STATUS = 60


class Kind(StrEnum):
    REFUND = "refund"
    CHANGE_STATUS = "change_status"
    CHANGE_LIMIT = "change_limit"


@dataclass(frozen=True, slots=True)
class Refund:
    proposer: str
    approver: str | None
    order: str
    amount: Decimal
    currency: str
    recipient: str


@dataclass(frozen=True, slots=True)
class StatusChange:
    proposer: str
    approver: str | None
    order: str
    status: str


@dataclass(frozen=True, slots=True)
class LimitChange:
    proposer: str
    approver: str | None
    limit: Decimal


type Proposal = Refund | StatusChange | LimitChange


def parse(raw: object) -> Proposal:
    if not isinstance(raw, Mapping):
        raise InvalidRequest("the proposal must be a JSON object")
    body = {str(key): value for key, value in raw.items()}
    kind = _kind(body)
    proposer = _matching(body, "proposer", _ID)
    approver = _matching(body, "approver", _ID) if body.get("approver") else None
    match kind:
        case Kind.REFUND:
            return Refund(
                proposer=proposer,
                approver=approver,
                order=_matching(body, "order", _ID),
                amount=Decimal(_matching(body, "amount", _MONEY)),
                currency=_matching(body, "currency", _CURRENCY),
                recipient=_matching(body, "recipient", _ID),
            )
        case Kind.CHANGE_STATUS:
            return StatusChange(proposer, approver, _matching(body, "order", _ID), _status(body))
        case Kind.CHANGE_LIMIT:
            return LimitChange(proposer, approver, Decimal(_matching(body, "limit", _MONEY)))


def _kind(body: Mapping[str, object]) -> Kind:
    try:
        return Kind(_text(body, "kind"))
    except ValueError as error:
        raise InvalidRequest(f"kind must be one of {', '.join(Kind)}") from error


def _text(body: Mapping[str, object], field: str) -> str:
    value = body.get(field)
    if not isinstance(value, str):
        raise InvalidRequest(f"{field} must be a string")
    return value


def _matching(body: Mapping[str, object], field: str, pattern: re.Pattern[str]) -> str:
    value = _text(body, field)
    if not pattern.fullmatch(value):
        raise InvalidRequest(f"{field} has the wrong format")
    return value


def _status(body: Mapping[str, object]) -> str:
    value = _text(body, "status").strip()
    if not 0 < len(value) <= _MAX_STATUS:
        raise InvalidRequest(f"status must have 1 to {_MAX_STATUS} characters")
    return value
