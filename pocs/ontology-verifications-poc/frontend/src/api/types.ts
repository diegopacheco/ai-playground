type Signed = { readonly proposer: string; readonly approver: string | null };

export type Refund = Signed & {
  readonly kind: "refund";
  readonly order: string;
  readonly amount: string;
  readonly currency: string;
  readonly recipient: string;
};
export type StatusChange = Signed & { readonly kind: "change_status"; readonly order: string; readonly status: string };
export type LimitChange = Signed & { readonly kind: "change_limit"; readonly limit: string };
export type Proposal = Refund | StatusChange | LimitChange;
export type Kind = Proposal["kind"];

export type RuleResult = {
  readonly rule: string;
  readonly name: string;
  readonly passed: boolean;
  readonly message: string | null;
  readonly value: string | null;
};
export type InferredType = { readonly subject: string; readonly type: string };
export type Verdict = {
  readonly allowed: boolean;
  readonly rules: readonly RuleResult[];
  readonly inferred: readonly InferredType[];
};
export type Decision = {
  readonly id: number;
  readonly at: string;
  readonly proposal: Proposal;
  readonly verdict: Verdict;
  readonly executed: boolean;
};

export type Order = {
  readonly id: string;
  readonly customer: string;
  readonly status: string;
  readonly payment: string;
  readonly total: string;
  readonly currency: string;
  readonly refunded: string | null;
};
export type Shop = { readonly orders: readonly Order[]; readonly refundLimit: string };

export type Scenario = {
  readonly id: string;
  readonly title: string;
  readonly proposal: Proposal;
  readonly violates: readonly string[];
};
export type ScenarioResult = {
  readonly scenario: Scenario;
  readonly verdict: Verdict;
  readonly asExpected: boolean;
};

export type LintResult = {
  readonly check: string;
  readonly description: string;
  readonly checked: number;
  readonly problems: readonly { readonly subject: string; readonly message: string }[];
};

export type Source = { readonly prefix: string; readonly name: string; readonly url: string; readonly terms: number };
export type OntologyClass = {
  readonly id: string;
  readonly label: string;
  readonly comment: string;
  readonly vocabulary: string;
  readonly parents: readonly string[];
  readonly inferred: boolean;
};
export type OntologyProperty = {
  readonly id: string;
  readonly label: string;
  readonly comment: string;
  readonly vocabulary: string;
  readonly domain: readonly string[];
  readonly range: readonly string[];
};
export type Rule = {
  readonly id: string;
  readonly name: string;
  readonly message: string;
  readonly target: string;
  readonly source: string;
};
export type Ontology = {
  readonly sources: readonly Source[];
  readonly classes: readonly OntologyClass[];
  readonly properties: readonly OntologyProperty[];
  readonly transitions: readonly { readonly source: string; readonly target: string }[];
  readonly rules: readonly Rule[];
};
