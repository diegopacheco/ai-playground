import { Reader, readList } from "./reader";
import type {
  Decision,
  LintResult,
  Ontology,
  Order,
  Proposal,
  Scenario,
  ScenarioResult,
  Shop,
  Verdict,
} from "./types";

export function decodeShop(raw: unknown): Shop {
  const shop = new Reader(raw, "shop");
  return { orders: shop.list("orders", order), refundLimit: shop.string("refund_limit") };
}

export function decodeDecision(raw: unknown): Decision {
  return decision(new Reader(raw, "decision"));
}

export function decodeDecisions(raw: unknown): readonly Decision[] {
  return readList(raw, "decisions", decision);
}

export function decodeScenarios(raw: unknown): readonly Scenario[] {
  return readList(raw, "scenarios", scenario);
}

export function decodeScenarioResults(raw: unknown): readonly ScenarioResult[] {
  return readList(raw, "results", (item) => ({
    scenario: item.child("scenario", scenario),
    verdict: item.child("verdict", verdict),
    asExpected: item.boolean("as_expected"),
  }));
}

export function decodeLint(raw: unknown): readonly LintResult[] {
  return readList(raw, "lint", (item) => ({
    check: item.string("check"),
    description: item.string("description"),
    checked: item.number("checked"),
    problems: item.list("problems", (problem) => ({
      subject: problem.string("subject"),
      message: problem.string("message"),
    })),
  }));
}

export function decodeOntology(raw: unknown): Ontology {
  const ontology = new Reader(raw, "ontology");
  return {
    sources: ontology.list("sources", (item) => ({
      prefix: item.string("prefix"),
      name: item.string("name"),
      url: item.string("url"),
      terms: item.number("terms"),
    })),
    classes: ontology.list("classes", (item) => ({
      ...term(item),
      parents: item.strings("parents"),
      inferred: item.boolean("inferred"),
    })),
    properties: ontology.list("properties", (item) => ({
      ...term(item),
      domain: item.strings("domain"),
      range: item.strings("range"),
    })),
    transitions: ontology.list("transitions", (item) => ({
      source: item.string("source"),
      target: item.string("target"),
    })),
    rules: ontology.list("rules", (item) => ({
      id: item.string("id"),
      name: item.string("name"),
      message: item.string("message"),
      target: item.string("target"),
      source: item.string("source"),
    })),
  };
}

function term(item: Reader) {
  return {
    id: item.string("id"),
    label: item.string("label"),
    comment: item.string("comment"),
    vocabulary: item.string("vocabulary"),
  };
}

function order(item: Reader): Order {
  return {
    id: item.string("id"),
    customer: item.string("customer"),
    status: item.string("status"),
    payment: item.string("payment"),
    total: item.string("total"),
    currency: item.string("currency"),
    refunded: item.optionalString("refunded"),
  };
}

function proposal(item: Reader): Proposal {
  const signed = { proposer: item.string("proposer"), approver: item.optionalString("approver") };
  const kind = item.string("kind");
  switch (kind) {
    case "refund":
      return {
        ...signed,
        kind,
        order: item.string("order"),
        amount: item.string("amount"),
        currency: item.string("currency"),
        recipient: item.string("recipient"),
      };
    case "change_status":
      return { ...signed, kind, order: item.string("order"), status: item.string("status") };
    case "change_limit":
      return { ...signed, kind, limit: item.string("limit") };
    default:
      throw new TypeError(`unknown proposal kind ${kind}`);
  }
}

function verdict(item: Reader): Verdict {
  return {
    allowed: item.boolean("allowed"),
    rules: item.list("rules", (rule) => ({
      rule: rule.string("rule"),
      name: rule.string("name"),
      passed: rule.boolean("passed"),
      message: rule.optionalString("message"),
      value: rule.optionalString("value"),
    })),
    inferred: item.list("inferred", (fact) => ({ subject: fact.string("subject"), type: fact.string("type") })),
  };
}

function decision(item: Reader): Decision {
  return {
    id: item.number("id"),
    at: item.string("at"),
    proposal: item.child("proposal", proposal),
    verdict: item.child("verdict", verdict),
    executed: item.boolean("executed"),
  };
}

function scenario(item: Reader): Scenario {
  return {
    id: item.string("id"),
    title: item.string("title"),
    proposal: item.child("proposal", proposal),
    violates: item.strings("violates"),
  };
}
