from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

from pyshacl import validate
from pyshacl.errors import ReportableRuntimeError
from rdflib import OWL, RDF, RDFS, SH, Graph, URIRef
from rdflib.term import Node

from ontology_gate.errors import NothingChecked
from ontology_gate.gate import find, infer
from ontology_gate.vocabulary import SCHEMA, Ontology, compact, prefix_of, used_terms


@dataclass(frozen=True, slots=True)
class Problem:
    subject: str
    message: str


@dataclass(frozen=True, slots=True)
class LintResult:
    check: str
    description: str
    checked: int
    problems: tuple[Problem, ...]

    def passed(self) -> bool:
        return self.checked > 0 and not self.problems


type Items = tuple[int, Iterable[Problem]]
type Check = Callable[[Ontology], Items]


def run(ontology: Ontology) -> list[LintResult]:
    return [_run(name, description, check, ontology) for name, description, check in CHECKS]


def _run(name: str, description: str, check: Check, ontology: Ontology) -> LintResult:
    try:
        checked, problems = check(ontology)
    except (NothingChecked, ReportableRuntimeError) as error:
        checked, problems = 0, [Problem("rules.ttl", str(error))]
    return LintResult(name, description, checked, tuple(sorted(problems, key=lambda p: (p.subject, p.message))))


def _terms_exist(ontology: Ontology) -> Items:
    used = used_terms(ontology.shop) | used_terms(ontology.rules) | used_terms(ontology.orders)
    known = set(ontology.published.subjects()) | set(ontology.shop.subjects(RDF.type))
    return len(used), [
        Problem(compact(term), "is used but no vocabulary defines it") for term in used if term not in known
    ]


def _terms_documented(ontology: Ontology) -> Items:
    terms = _shop_terms(ontology)
    return len(terms), [
        Problem(compact(term), f"has no {compact(predicate).rsplit('#', 1)[-1]}")
        for term in terms
        for predicate in (RDFS.label, RDFS.comment)
        if ontology.shop.value(term, predicate) is None
    ]


def _classes_anchored(ontology: Ontology) -> Items:
    classes = [term for term in _shop_terms(ontology) if (term, RDF.type, OWL.Class) in ontology.shop]
    return len(classes), [
        Problem(compact(term), "does not descend from a schema.org or PROV-O class")
        for term in classes
        if not any(
            prefix_of(parent) in ("schema", "prov") and (parent, None, None) in ontology.published
            for parent in _ancestors(ontology.shop, term, RDFS.subClassOf)
        )
    ]


def _rules_complete(ontology: Ontology) -> Items:
    rules = _rules(ontology)
    return len(rules), [
        Problem(compact(rule), f"has no {compact(predicate).rsplit('#', 1)[-1]}")
        for rule in rules
        for predicate in (RDFS.label, SH.message, SH.severity, SH.targetClass)
        if ontology.rules.value(rule, predicate) is None
    ]


def _rules_well_formed(ontology: Ontology) -> Items:
    rules = _rules(ontology)
    validate(Graph(), shacl_graph=ontology.rules, meta_shacl=True)
    return len(rules), []


def _checks_not_vacuous(ontology: Ontology) -> Items:
    required = {
        (path, kind)
        for shape, path in ontology.rules.subject_objects(SH.path)
        for kind in _classes_required(ontology.rules, shape)
    }
    expected = {
        (path, kind)
        for path, kind in ontology.shop.subject_objects(SCHEMA.rangeIncludes)
        if (path, RDF.type, OWL.ObjectProperty) in ontology.shop
    }
    class_checks = required | expected
    return len(class_checks), [
        Problem(compact(path), f"has an rdfs:range that turns any value into a {compact(kind)}, forged ones included")
        for path, kind in class_checks
        if kind in _inferred_range(ontology.terms, path)
    ]


def _domains_respected(ontology: Ontology) -> Items:
    uses = [
        (subject, predicate)
        for subject, predicate, _ in ontology.orders
        if isinstance(predicate, URIRef) and list(ontology.terms.objects(predicate, SCHEMA.domainIncludes))
    ]
    return len(uses), [
        Problem(compact(subject), f"uses {compact(predicate)} outside its domain")
        for subject, predicate in uses
        if not _in_domain(ontology, subject, predicate)
    ]


def _orders_consistent(ontology: Ontology) -> Items:
    data = infer(ontology.terms, ontology.orders)
    targets = {
        node for target in ontology.rules.objects(None, SH.targetClass) for node in data.subjects(RDF.type, target)
    }
    return len(targets), [
        Problem(compact(finding.focus), f"breaks {compact(finding.rule)}: {finding.message}")
        for finding in find(data, ontology.rules)
    ]


def _shop_terms(ontology: Ontology) -> list[Node]:
    kinds = (OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty)
    return [term for kind in kinds for term in ontology.shop.subjects(RDF.type, kind) if prefix_of(term) == "shop"]


def _rules(ontology: Ontology) -> list[Node]:
    return list(ontology.rules.subjects(RDF.type, SH.NodeShape))


def _classes_required(rules: Graph, shape: Node) -> Iterator[Node]:
    yield from rules.objects(shape, SH["class"])
    for options in rules.objects(shape, SH["or"]):
        for option in rules.items(options):
            yield from rules.objects(option, SH["class"])


def _inferred_range(terms: Graph, path: Node) -> set[Node]:
    return {
        ancestor
        for parent in _ancestors(terms, path, RDFS.subPropertyOf)
        for declared in terms.objects(parent, RDFS.range)
        for ancestor in _ancestors(terms, declared, RDFS.subClassOf)
    }


def _ancestors(graph: Graph, term: Node, predicate: URIRef) -> set[Node]:
    return {node for node in graph.transitive_objects(term, predicate) if node is not None}


def _in_domain(ontology: Ontology, subject: Node, predicate: Node) -> bool:
    allowed = set(ontology.terms.objects(predicate, SCHEMA.domainIncludes))
    types = {
        ancestor
        for kind in ontology.orders.objects(subject, RDF.type)
        for ancestor in _ancestors(ontology.terms, kind, RDFS.subClassOf)
    }
    return bool(allowed & types)


CHECKS: tuple[tuple[str, str, Check], ...] = (
    ("terms-exist", "Every schema.org, PROV-O and shop term in use is defined", _terms_exist),
    ("terms-documented", "Every shop term has a label and a comment", _terms_documented),
    ("classes-anchored", "Every shop class descends from schema.org or PROV-O", _classes_anchored),
    ("rules-complete", "Every rule has a label, message, severity and target", _rules_complete),
    ("rules-well-formed", "The rules are valid SHACL", _rules_well_formed),
    ("checks-not-vacuous", "Inference never makes a class check pass by itself", _checks_not_vacuous),
    ("domains-respected", "Order data uses properties on the right classes", _domains_respected),
    ("orders-consistent", "Actions already recorded in the order data break no rule", _orders_consistent),
)
