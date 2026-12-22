import { expect, test } from "vitest";
import { aRefund } from "../test/builders";
import {
  decodeDecisions,
  decodeLint,
  decodeOntology,
  decodeScenarioResults,
  decodeScenarios,
  decodeShop,
} from "./decoders";

const rule = { rule: "refund-once", name: "Once", passed: false, message: "Refunded", value: "data:refund-O-1002" };
const verdict = { allowed: false, rules: [rule], inferred: [{ subject: "data:O-1002", type: "shop:PaidOrder" }] };
const term = { id: "shop:x", label: "x", comment: "", vocabulary: "shop" };

test("a scenario result keeps the proposal, the verdict and the match", () => {
  const scenario = { id: "twice", title: "Twice", proposal: aRefund, violates: ["refund-once"] };

  expect(decodeScenarioResults([{ scenario, verdict, as_expected: true }])).toEqual([
    { scenario, verdict, asExpected: true },
  ]);
});

test("every kind of proposal is read from the decision log", () => {
  const signed = { proposer: "planner-agent", approver: "dana" };
  const proposals = [
    aRefund,
    { ...signed, kind: "change_status", order: "O-1004", status: "OrderInTransit" },
    { ...signed, kind: "change_limit", limit: "1000.00" },
  ];
  const raw = proposals.map((proposal, id) => ({ id, at: "2026-12-21T00:00:00Z", proposal, verdict, executed: false }));

  expect(decodeDecisions(raw).map((decision) => decision.proposal)).toEqual(proposals);
});

test("an order without a refund stays without one", () => {
  const order = {
    id: "O-1",
    customer: "ana",
    status: "OrderDelivered",
    payment: "PaymentComplete",
    total: "1.00",
    currency: "USD",
    refunded: null,
  };

  expect(decodeShop({ orders: [order], refund_limit: "500.00" })).toEqual({ orders: [order], refundLimit: "500.00" });
});

test("the ontology and its lint report are read whole", () => {
  const ontology = {
    sources: [{ prefix: "shop", name: "Shop", url: "https://x", terms: 1 }],
    classes: [{ ...term, parents: ["schema:Thing"], inferred: true }],
    properties: [{ ...term, domain: ["shop:x"], range: [] }],
    transitions: [{ source: "a", target: "b" }],
    rules: [{ id: "r", name: "R", message: "m", target: "shop:x", source: "s" }],
  };
  const lint = [{ check: "c", description: "d", checked: 1, problems: [{ subject: "s", message: "m" }] }];

  expect(decodeOntology(ontology)).toEqual(ontology);
  expect(decodeLint(lint)).toEqual(lint);
});

test.each([
  ["an unknown action", [{ id: "x", title: "X", violates: [], proposal: { ...aRefund, kind: "teleport" } }], "teleport"],
  ["a missing list", {}, "scenarios is not a list"],
  ["a wrong rule list", [{ id: "x", title: "X", violates: [1], proposal: aRefund }], "violates is not a list of strings"],
  ["a missing proposal", [{ id: "x", title: "X", violates: [] }], "scenarios[0].proposal is not an object"],
])("%s is refused with the place it went wrong", (_, raw, message) => {
  expect(() => decodeScenarios(raw)).toThrow(message);
});
