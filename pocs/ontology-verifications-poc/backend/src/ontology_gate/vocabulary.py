from dataclasses import dataclass
from pathlib import Path

from rdflib import OWL, RDF, RDFS, Graph, Namespace, URIRef
from rdflib.term import Node

from ontology_gate.errors import MissingFact

SCHEMA = Namespace("https://schema.org/")
PROV = Namespace("http://www.w3.org/ns/prov#")
SHOP = Namespace("https://ontology-gate.local/shop#")
RULE = Namespace("https://ontology-gate.local/rules#")
DATA = Namespace("https://ontology-gate.local/data#")

PREFIXES = {"schema": SCHEMA, "prov": PROV, "shop": SHOP, "rule": RULE, "data": DATA}
VOCABULARIES = ("schema", "prov", "shop")
_HIERARCHY = (RDF.type, RDFS.subClassOf, RDFS.subPropertyOf, RDFS.range, RDFS.domain)
_DESCRIPTION = (RDFS.label, RDFS.comment, PROV.definition, SCHEMA.domainIncludes, SCHEMA.rangeIncludes)


@dataclass(frozen=True, slots=True)
class Ontology:
    published: Graph
    shop: Graph
    rules: Graph
    orders: Graph
    terms: Graph


def load(directory: Path) -> Ontology:
    published = _parse(directory / "vendor" / "schemaorg.ttl", directory / "vendor" / "prov-o.ttl")
    shop = _parse(directory / "shop.ttl")
    rules = _parse(directory / "rules.ttl")
    orders = _parse(directory / "orders.ttl")
    seeds = published_terms(shop) | published_terms(rules) | published_terms(orders)
    order_statuses = set(published.subjects(RDF.type, SCHEMA.OrderStatus))
    terms = _module(published, seeds | order_statuses) + shop
    bind(terms)
    return Ontology(published, shop, rules, orders, terms)


def compact(term: Node) -> str:
    text = str(term)
    for prefix, namespace in PREFIXES.items():
        if text.startswith(str(namespace)):
            return f"{prefix}:{text.removeprefix(str(namespace))}"
    return text


def one(graph: Graph, subject: Node, predicate: Node) -> Node:
    value = graph.value(subject, predicate)
    if value is None:
        raise MissingFact(f"{compact(subject)} has no {compact(predicate)}")
    return value


def text(graph: Graph, subject: Node, predicate: Node) -> str:
    return str(one(graph, subject, predicate))


def prefix_of(term: Node) -> str:
    return compact(term).split(":", 1)[0]


def used_terms(graph: Graph) -> set[URIRef]:
    return {node for triple in graph for node in triple if isinstance(node, URIRef) and prefix_of(node) in VOCABULARIES}


def published_terms(graph: Graph) -> set[Node]:
    return {term for term in used_terms(graph) if prefix_of(term) != "shop"}


def _parse(*paths: Path) -> Graph:
    graph = Graph()
    for path in paths:
        graph.parse(path, format="turtle")
    bind(graph)
    return graph


def bind(graph: Graph) -> None:
    for prefix, namespace in PREFIXES.items():
        graph.bind(prefix, namespace, override=True, replace=True)


def _module(published: Graph, seeds: set[Node]) -> Graph:
    module = Graph()
    pending = set(seeds)
    seen: set[Node] = set()
    while pending:
        term = pending.pop()
        seen.add(term)
        for predicate in _HIERARCHY:
            for parent in published.objects(term, predicate):
                if not isinstance(parent, URIRef):
                    continue
                module.add((term, predicate, parent))
                if parent not in seen and parent != OWL.Thing:
                    pending.add(parent)
        for predicate in _DESCRIPTION:
            for value in published.objects(term, predicate):
                module.add((term, predicate, value))
    return module
