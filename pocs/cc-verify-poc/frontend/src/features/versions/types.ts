import { list, num, object, text } from "../../shared/parse";

export type TermsVersion = {
  readonly version: string;
  readonly name: string;
  readonly annualRatePercent: number;
  readonly minAmount: number;
  readonly maxAmount: number;
  readonly minTermMonths: number;
  readonly maxTermMonths: number;
};

export type PolicyVersion = {
  readonly version: string;
  readonly name: string;
  readonly maxPaymentSharePercent: number;
  readonly approveFrom: number;
  readonly reviewFrom: number;
};

export type Versions = {
  readonly activePolicy: string;
  readonly activeTerms: string;
  readonly policies: readonly PolicyVersion[];
  readonly terms: readonly TermsVersion[];
};

export type Active = { readonly policy: PolicyVersion; readonly terms: TermsVersion };

export type SwitchVersions = { readonly policyVersion: string; readonly termsVersion: string };

function parseTerms(raw: unknown): TermsVersion {
  const o = object(raw);
  return {
    version: text(o, "version"),
    name: text(o, "name"),
    annualRatePercent: num(o, "annualRatePercent"),
    minAmount: num(o, "minAmount"),
    maxAmount: num(o, "maxAmount"),
    minTermMonths: num(o, "minTermMonths"),
    maxTermMonths: num(o, "maxTermMonths"),
  };
}

function parsePolicy(raw: unknown): PolicyVersion {
  const o = object(raw);
  return {
    version: text(o, "version"),
    name: text(o, "name"),
    maxPaymentSharePercent: num(o, "maxPaymentSharePercent"),
    approveFrom: num(o, "approveFrom"),
    reviewFrom: num(o, "reviewFrom"),
  };
}

export function parseVersions(raw: unknown): Versions {
  const o = object(raw);
  return {
    activePolicy: text(o, "activePolicy"),
    activeTerms: text(o, "activeTerms"),
    policies: list(o["policies"], parsePolicy),
    terms: list(o["terms"], parseTerms),
  };
}

export function activeOf(v: Versions): Active {
  const policy = v.policies.find((p) => p.version === v.activePolicy);
  const terms = v.terms.find((t) => t.version === v.activeTerms);
  if (!policy || !terms) throw new Error(`active versions ${v.activePolicy}/${v.activeTerms} are not in the catalog`);
  return { policy, terms };
}
