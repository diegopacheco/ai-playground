import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import type { ReactElement } from "react";
import { type GateApi, GateApiContext } from "../api/gateApi";
import type { Decision, OntologyClass, Refund, Rule, RuleResult } from "../api/types";

export const aRefund: Refund = {
  kind: "refund",
  proposer: "refund-agent",
  approver: null,
  order: "O-1002",
  amount: "80.00",
  currency: "USD",
  recipient: "bruno",
};

export const passing: RuleResult = {
  rule: "within-total",
  name: "Refund stays within the invoice total",
  passed: true,
  message: null,
  value: null,
};

export const breaking: RuleResult = {
  rule: "refund-once",
  name: "An order is refunded once",
  passed: false,
  message: "This order already has a completed refund.",
  value: "data:refund-O-1002",
};

export function aDecision(rules: readonly RuleResult[], executed = false): Decision {
  return {
    id: 1,
    at: "2026-12-21T00:00:00Z",
    proposal: aRefund,
    verdict: {
      allowed: rules.every((rule) => rule.passed),
      rules,
      inferred: [{ subject: "data:O-1002", type: "shop:PaidOrder" }],
    },
    executed,
  };
}

export function aClass(id: string, parents: readonly string[] = []): OntologyClass {
  return { id, label: id, comment: "", vocabulary: id.split(":")[0] ?? "", parents, inferred: false };
}

export function aRule(id: string, target: string): Rule {
  return { id, name: id, message: "", target, source: "" };
}

export function fakeApi(overrides: Partial<GateApi> = {}): GateApi {
  return {
    shop: async () => ({ orders: [], refundLimit: "500.00" }),
    decisions: async () => [],
    verify: async () => aDecision([passing]),
    execute: async () => aDecision([passing], true),
    reset: async () => ({ orders: [], refundLimit: "500.00" }),
    scenarios: async () => [],
    runScenarios: async () => [],
    ontology: async () => ({ sources: [], classes: [], properties: [], transitions: [], rules: [] }),
    lint: async () => [],
    ...overrides,
  };
}

export function renderWith(ui: ReactElement, api: GateApi = fakeApi()) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <GateApiContext value={api}>{ui}</GateApiContext>
    </QueryClientProvider>,
  );
}
