import re
from dataclasses import dataclass

from rdflib import OWL, RDF, RDFS, SH, Graph, URIRef
from rdflib.term import Node

from ontology_gate.vocabulary import PROV, SCHEMA, SHOP, VOCABULARIES, Ontology, bind, compact, one, prefix_of, text


@dataclass(frozen=True, slots=True)
class Source:
    prefix: str
    name: str
    url: str
    terms: int


@dataclass(frozen=True, slots=True)
class ClassView:
    id: str
    label: str
    comment: str
    vocabulary: str
    parents: tuple[str, ...]
    inferred: bool


@dataclass(frozen=True, slots=True)
class PropertyView:
    id: str
    label: str
    comment: str
    vocabulary: str
    domain: tuple[str, ...]
    range: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Transition:
    source: str
    target: str


@dataclass(frozen=True, slots=True)
class RuleView:
    id: str
    name: str
    message: str
    target: str
    source: str


@dataclass(frozen=True, slots=True)
class Catalog:
    sources: tuple[Source, ...]
    classes: tuple[ClassView, ...]
    properties: tuple[PropertyView, ...]
    transitions: tuple[Transition, ...]
    rules: tuple[RuleView, ...]


_BREAK = re.compile(r"\\n|\n")
_MARKUP = re.compile(r"\[\[(?P<wiki>[^\]]+)\]\]|\[(?P<link>[^\]]+)\]\([^)]*\)|</?[a-z][^>]*>")

PUBLISHED = (
    ("schema", "schema.org", "https://schema.org"),
    ("prov", "W3C PROV-O", "https://www.w3.org/TR/prov-o/"),
    ("shop", "Shop ontology", "https://ontology-gate.local/shop"),
)


def build(ontology: Ontology) -> Catalog:
    classes = _typed(ontology.terms, RDFS.Class, OWL.Class)
    properties = _typed(ontology.terms, RDF.Property, OWL.ObjectProperty, OWL.DatatypeProperty)
    return Catalog(
        sources=tuple(
            Source(prefix, name, url, sum(prefix_of(term) == prefix for term in classes + properties))
            for prefix, name, url in PUBLISHED
        ),
        classes=tuple(_class(ontology.terms, term) for term in classes),
        properties=tuple(_property(ontology.terms, term, set(classes)) for term in properties),
        transitions=tuple(
            sorted(
                (Transition(compact(a), compact(b)) for a, b in ontology.terms.subject_objects(SHOP.canBecome)),
                key=lambda item: (item.source, item.target),
            )
        ),
        rules=tuple(_rule(ontology.rules, rule) for rule in _typed(ontology.rules, SH.NodeShape)),
    )


def _typed(graph: Graph, *kinds: Node) -> list[Node]:
    found = {
        term
        for kind in kinds
        for term in graph.subjects(RDF.type, kind)
        if isinstance(term, URIRef) and prefix_of(term) in (*VOCABULARIES, "rule")
    }
    return sorted(found, key=compact)


def _class(terms: Graph, term: Node) -> ClassView:
    return ClassView(
        id=compact(term),
        label=text(terms, term, RDFS.label),
        comment=_comment(terms, term),
        vocabulary=prefix_of(term),
        parents=_names(terms, term, RDFS.subClassOf),
        inferred=terms.value(term, OWL.equivalentClass) is not None,
    )


def _property(terms: Graph, term: Node, classes: set[Node]) -> PropertyView:
    return PropertyView(
        id=compact(term),
        label=text(terms, term, RDFS.label),
        comment=_comment(terms, term),
        vocabulary=prefix_of(term),
        domain=_names(terms, term, SCHEMA.domainIncludes, RDFS.domain, known=classes),
        range=_names(terms, term, SCHEMA.rangeIncludes, RDFS.range, known=classes),
    )


def _comment(terms: Graph, term: Node) -> str:
    return first_paragraph(str(terms.value(term, RDFS.comment) or terms.value(term, PROV.definition) or ""))


def first_paragraph(comment: str) -> str:
    paragraph = _BREAK.split(comment, maxsplit=1)[0]
    return _MARKUP.sub(lambda found: found["wiki"] or found["link"] or "", paragraph).strip()


def _names(terms: Graph, term: Node, *predicates: Node, known: set[Node] | None = None) -> tuple[str, ...]:
    return tuple(
        sorted(
            compact(value)
            for predicate in predicates
            for value in terms.objects(term, predicate)
            if isinstance(value, URIRef) and (known is None or value in known)
        )
    )


def _rule(rules: Graph, rule: Node) -> RuleView:
    description = Graph()
    bind(description)
    lines = rules.cbd(rule, target_graph=description).serialize(format="turtle").splitlines()
    return RuleView(
        id=compact(rule).removeprefix("rule:"),
        name=text(rules, rule, RDFS.label),
        message=text(rules, rule, SH.message),
        target=compact(one(rules, rule, SH.targetClass)),
        source="\n".join(line for line in lines if not line.startswith("@prefix")).strip(),
    )
