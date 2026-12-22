from dataclasses import replace

import pytest
from rdflib import Graph

from ontology_gate import lint
from ontology_gate.vocabulary import Ontology

PREFIXES = """
@prefix shop: <https://ontology-gate.local/shop#> .
@prefix rule: <https://ontology-gate.local/rules#> .
@prefix data: <https://ontology-gate.local/data#> .
@prefix schema: <https://schema.org/> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
"""

BROKEN = [
    ("terms-exist", "orders", "data:x schema:ordrStatus schema:OrderDelivered .", "schema:ordrStatus"),
    ("terms-documented", "shop", "shop:Bare a owl:Class ; rdfs:subClassOf schema:Order .", "shop:Bare"),
    ("classes-anchored", "shop", 'shop:Island a owl:Class ; rdfs:label "Island" .', "shop:Island"),
    ("rules-complete", "rules", "rule:silent a sh:NodeShape ; sh:targetClass schema:Order .", "rule:silent"),
    ("rules-well-formed", "rules", 'rule:bad a sh:NodeShape ; sh:property [ sh:minCount "one" ] .', "rules.ttl"),
    ("checks-not-vacuous", "terms", "shop:approvedBy rdfs:range prov:Person .", "shop:approvedBy"),
    ("domains-respected", "orders", "data:x a schema:Order ; schema:price 1.0 .", "data:x"),
    (
        "orders-consistent",
        "orders",
        """data:second a shop:RefundAction ; schema:object data:O-1002 ; schema:price 1.0 ;
        schema:priceCurrency "USD" ; schema:recipient data:bruno ; shop:proposedBy data:refund-agent .""",
        "data:second",
    ),
]


def extend(ontology: Ontology, part: str, turtle: str) -> Ontology:
    extra = Graph().parse(data=PREFIXES + turtle, format="turtle")
    return replace(ontology, **{part: getattr(ontology, part) + extra})


def result(ontology: Ontology, check: str) -> lint.LintResult:
    return next(item for item in lint.run(ontology) if item.check == check)


def test_the_shipped_ontology_passes_every_check_with_something_checked(ontology: Ontology) -> None:
    results = lint.run(ontology)

    assert [item.check for item in results if not item.passed()] == []
    assert len(results) == 8


@pytest.mark.parametrize(("check", "part", "turtle", "subject"), BROKEN, ids=[case[0] for case in BROKEN])
def test_each_check_names_the_defect_it_exists_for(
    ontology: Ontology, check: str, part: str, turtle: str, subject: str
) -> None:
    found = result(extend(ontology, part, turtle), check)

    assert not found.passed()
    assert subject in [problem.subject for problem in found.problems]


def test_every_check_has_a_defect_that_breaks_it() -> None:
    assert {case[0] for case in BROKEN} == {name for name, _, _ in lint.CHECKS}


def test_a_check_that_looked_at_nothing_does_not_pass(ontology: Ontology) -> None:
    assert not result(replace(ontology, rules=Graph()), "rules-complete").passed()
