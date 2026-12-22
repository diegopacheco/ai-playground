from dataclasses import dataclass

from owlrl import DeductiveClosure, OWLRL_Semantics
from pyshacl import validate
from rdflib import RDF, RDFS, SH, Graph
from rdflib.term import Node

from ontology_gate.errors import NothingChecked
from ontology_gate.facts import PROPOSAL, describe
from ontology_gate.proposal import Proposal
from ontology_gate.vocabulary import SCHEMA, VOCABULARIES, compact, prefix_of, text


@dataclass(frozen=True, slots=True)
class RuleResult:
    rule: str
    name: str
    passed: bool
    message: str | None
    value: str | None


@dataclass(frozen=True, slots=True)
class InferredType:
    subject: str
    type: str


@dataclass(frozen=True, slots=True)
class Verdict:
    allowed: bool
    rules: tuple[RuleResult, ...]
    inferred: tuple[InferredType, ...]

    def violated(self) -> list[str]:
        return [result.rule for result in self.rules if not result.passed]


@dataclass(frozen=True, slots=True)
class Finding:
    focus: Node
    rule: Node
    message: str
    value: str | None


class Gate:
    def __init__(self, terms: Graph, rules: Graph) -> None:
        self._terms = terms
        self._rules = rules

    def check(self, state: Graph, proposal: Proposal) -> Verdict:
        stated = state + describe(proposal)
        inferred = infer(self._terms, stated)
        applicable = self._applicable(inferred)
        if not applicable:
            raise NothingChecked("no rule applies to this proposal, so it cannot be verified")
        broken = {finding.rule: finding for finding in find(inferred, self._rules) if finding.focus == PROPOSAL}
        results = tuple(self._result(rule, broken.get(rule)) for rule in applicable)
        return Verdict(not broken, results, _new_types(stated, inferred))

    def _applicable(self, inferred: Graph) -> list[Node]:
        rules = {
            rule
            for rule, target in self._rules.subject_objects(SH.targetClass)
            if (PROPOSAL, RDF.type, target) in inferred
        }
        return sorted(rules, key=str)

    def _result(self, rule: Node, finding: Finding | None) -> RuleResult:
        return RuleResult(
            rule=compact(rule).removeprefix("rule:"),
            name=text(self._rules, rule, RDFS.label),
            passed=finding is None,
            message=finding.message if finding else None,
            value=finding.value if finding else None,
        )


def infer(terms: Graph, stated: Graph) -> Graph:
    graph = terms + stated
    DeductiveClosure(OWLRL_Semantics).expand(graph)
    return graph


def find(data: Graph, rules: Graph) -> list[Finding]:
    _, report, summary = validate(data, shacl_graph=rules)
    if not isinstance(report, Graph):
        raise NothingChecked(f"the SHACL engine failed: {summary}")
    findings = [_finding(report, rules, result) for result in report.subjects(RDF.type, SH.ValidationResult)]
    return sorted(findings, key=lambda item: (str(item.rule), str(item.focus), item.value or ""), reverse=True)


def _finding(report: Graph, rules: Graph, result: Node) -> Finding:
    focus = report.value(result, SH.focusNode)
    shape = report.value(result, SH.sourceShape)
    if focus is None or shape is None:
        raise NothingChecked("the SHACL report has a result with no focus node or shape")
    value = report.value(result, SH.value)
    return Finding(
        focus=focus,
        rule=rules.value(predicate=SH.property, object=shape) or shape,
        message=str(report.value(result, SH.resultMessage)),
        value=compact(value) if value is not None else None,
    )


def _new_types(stated: Graph, inferred: Graph) -> tuple[InferredType, ...]:
    order = stated.value(PROPOSAL, SCHEMA.object)
    invoice = stated.value(order, SCHEMA.partOfInvoice) if order is not None else None
    subjects = [node for node in (PROPOSAL, order, invoice) if node is not None]
    return tuple(
        InferredType(compact(subject), compact(kind))
        for subject in subjects
        for kind in sorted(inferred.objects(subject, RDF.type), key=str)
        if prefix_of(kind) in VOCABULARIES and (subject, RDF.type, kind) not in stated
    )
