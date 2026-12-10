import { describe, expect, test } from "bun:test";
import { activeOf, parseVersions } from "./types";

const raw = {
  activePolicy: "P2",
  activeTerms: "T1",
  policies: [
    { version: "P1", name: "Balanced", maxPaymentSharePercent: 45, approveFrom: 70, reviewFrom: 50 },
    { version: "P2", name: "Strict", maxPaymentSharePercent: 40, approveFrom: 75, reviewFrom: 60 },
  ],
  terms: [{ version: "T1", name: "Standard", annualRatePercent: 9, minAmount: 1000, maxAmount: 100000, minTermMonths: 6, maxTermMonths: 60 }],
};

describe("the active versions drive the apply form", () => {
  test("active policy and terms are resolved from the catalog", () => {
    const active = activeOf(parseVersions(raw));
    expect(active.policy.approveFrom).toBe(75);
    expect(active.terms.maxAmount).toBe(100000);
  });

  test("an active version missing from the catalog fails loud instead of using the wrong limits", () => {
    expect(() => activeOf(parseVersions({ ...raw, activeTerms: "T9" }))).toThrow("active versions P2/T9 are not in the catalog");
  });

  test("a malformed catalog is refused", () => {
    expect(() => parseVersions({ ...raw, terms: [{ version: "T1" }] })).toThrow();
  });
});
