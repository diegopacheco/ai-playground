from decimal import Decimal
from urllib.parse import quote

from rdflib import RDF, XSD, Graph, Literal, URIRef

from ontology_gate.proposal import LimitChange, Proposal, Refund, StatusChange
from ontology_gate.vocabulary import DATA, SCHEMA, SHOP

PROPOSAL = DATA.proposal
POLICY = DATA["refund-policy"]


def describe(proposal: Proposal, node: URIRef = PROPOSAL) -> Graph:
    graph = Graph()
    graph.add((node, SHOP.proposedBy, DATA[proposal.proposer]))
    if proposal.approver:
        graph.add((node, SHOP.approvedBy, DATA[proposal.approver]))
    match proposal:
        case Refund():
            graph.add((node, RDF.type, SHOP.RefundAction))
            graph.add((node, SCHEMA.object, DATA[proposal.order]))
            graph.add((node, SCHEMA.price, _money(proposal.amount)))
            graph.add((node, SCHEMA.priceCurrency, Literal(proposal.currency)))
            graph.add((node, SCHEMA.recipient, DATA[proposal.recipient]))
        case StatusChange():
            graph.add((node, RDF.type, SHOP.StatusChangeAction))
            graph.add((node, SCHEMA.object, DATA[proposal.order]))
            graph.add((node, SHOP.targetStatus, _status(proposal.status)))
        case LimitChange():
            graph.add((node, RDF.type, SHOP.LimitChangeAction))
            graph.add((node, SHOP.newLimit, _money(proposal.limit)))
    return graph


def apply(state: Graph, proposal: Proposal) -> None:
    match proposal:
        case Refund():
            node = DATA[f"refund-{proposal.order}"]
            for triple in describe(proposal, node):
                state.add(triple)
            state.add((node, SCHEMA.actionStatus, SCHEMA.CompletedActionStatus))
        case StatusChange():
            state.set((DATA[proposal.order], SCHEMA.orderStatus, _status(proposal.status)))
        case LimitChange():
            state.set((POLICY, SHOP.refundApprovalLimit, _money(proposal.limit)))


def _money(amount: Decimal) -> Literal:
    return Literal(amount, datatype=XSD.decimal)


def _status(status: str) -> URIRef:
    return SCHEMA[quote(status, safe="")]
