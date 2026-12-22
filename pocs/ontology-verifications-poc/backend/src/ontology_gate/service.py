from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from threading import Lock

from rdflib import RDF, Graph
from rdflib.term import Node

from ontology_gate import facts, log
from ontology_gate.catalog import Catalog, build
from ontology_gate.gate import Gate, Verdict
from ontology_gate.lint import LintResult, run
from ontology_gate.proposal import Proposal
from ontology_gate.scenarios import Scenario, ScenarioResult
from ontology_gate.vocabulary import SCHEMA, SHOP, Ontology, compact, one, text

logger = log.get(__name__)
_HISTORY_SIZE = 50


@dataclass(frozen=True, slots=True)
class OrderView:
    id: str
    customer: str
    status: str
    payment: str
    total: Decimal
    currency: str
    refunded: Decimal | None


@dataclass(frozen=True, slots=True)
class ShopView:
    orders: tuple[OrderView, ...]
    refund_limit: Decimal


@dataclass(frozen=True, slots=True)
class Decision:
    id: int
    at: datetime
    proposal: Proposal
    verdict: Verdict
    executed: bool


class ShopService:
    def __init__(self, ontology: Ontology, scenarios: tuple[Scenario, ...], clock: Callable[[], datetime]) -> None:
        self._ontology = ontology
        self._scenarios = scenarios
        self._clock = clock
        self._gate = Gate(ontology.terms, ontology.rules)
        self._catalog = build(ontology)
        self._lock = Lock()
        self._start_over()

    def catalog(self) -> Catalog:
        return self._catalog

    def lint(self) -> list[LintResult]:
        return run(self._ontology)

    def scenarios(self) -> tuple[Scenario, ...]:
        return self._scenarios

    def run_scenarios(self) -> list[ScenarioResult]:
        return [self._run(scenario) for scenario in self._scenarios]

    def verify(self, proposal: Proposal) -> Decision:
        return self._decide(proposal, execute=False)

    def execute(self, proposal: Proposal) -> Decision:
        return self._decide(proposal, execute=True)

    def history(self) -> list[Decision]:
        with self._lock:
            return list(self._history)

    def reset(self) -> ShopView:
        with self._lock:
            self._start_over()
        return self.shop()

    def shop(self) -> ShopView:
        with self._lock:
            orders = sorted(self._state.subjects(RDF.type, SCHEMA.Order), key=str)
            return ShopView(
                orders=tuple(self._order(order) for order in orders),
                refund_limit=Decimal(text(self._state, facts.POLICY, SHOP.refundApprovalLimit)),
            )

    def _start_over(self) -> None:
        self._state = Graph() + self._ontology.orders
        self._history: deque[Decision] = deque(maxlen=_HISTORY_SIZE)
        self._next_id = 1

    def _decide(self, proposal: Proposal, execute: bool) -> Decision:
        with self._lock:
            verdict = self._gate.check(self._state, proposal)
            executed = execute and verdict.allowed
            if executed:
                facts.apply(self._state, proposal)
            decision = Decision(self._next_id, self._clock(), proposal, verdict, executed)
            self._next_id += 1
            self._history.appendleft(decision)
        logger.info("decision id=%s allowed=%s violated=%s", decision.id, verdict.allowed, verdict.violated())
        return decision

    def _run(self, scenario: Scenario) -> ScenarioResult:
        verdict = self._gate.check(self._ontology.orders, scenario.proposal)
        return ScenarioResult(scenario, verdict, tuple(verdict.violated()) == scenario.violates)

    def _order(self, order: Node) -> OrderView:
        state = self._state
        invoice = one(state, order, SCHEMA.partOfInvoice)
        total = one(state, invoice, SCHEMA.totalPaymentDue)
        refund = next(
            (node for node in state.subjects(SCHEMA.object, order) if (node, RDF.type, SHOP.RefundAction) in state),
            None,
        )
        return OrderView(
            id=text(state, order, SCHEMA.orderNumber),
            customer=compact(one(state, order, SCHEMA.customer)).removeprefix("data:"),
            status=compact(one(state, order, SCHEMA.orderStatus)).removeprefix("schema:"),
            payment=compact(one(state, invoice, SCHEMA.paymentStatus)).removeprefix("schema:"),
            total=Decimal(text(state, total, SCHEMA.value)),
            currency=text(state, total, SCHEMA.currency),
            refunded=Decimal(text(state, refund, SCHEMA.price)) if refund is not None else None,
        )
