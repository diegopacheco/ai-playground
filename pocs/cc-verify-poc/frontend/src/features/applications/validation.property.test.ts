import { describe, expect, test } from "bun:test";
import { forAll, type Rng } from "../../shared/testing/property";
import type { Active, TermsVersion } from "../versions/types";
import { type FormValues, INPUT_LIMITS, rulesFor, toNewApplication } from "./validation";

const BACKEND = { nameMax: 120, emailMax: 200, minYearlyIncome: 1200, maxYearlyIncome: 10_000_000, maxMonthlyDebts: 100_000 } as const;
const TERMS: readonly TermsVersion[] = [
  { version: "T1", name: "", annualRatePercent: 9, minAmount: 1000, maxAmount: 100000, minTermMonths: 6, maxTermMonths: 60 },
  { version: "T2", name: "", annualRatePercent: 7.5, minAmount: 1000, maxAmount: 150000, minTermMonths: 6, maxTermMonths: 72 },
];
const CENTS = /^\d+(\.\d{1,2})?$/;

function numberText(r: Rng): string {
  return r.pick([
    String(r.int(0, 20_000_000)),
    r.int(0, 200_000) + "." + r.text("0123456789", 4),
    "-" + r.int(0, 5000),
    r.int(1, 9) + "e" + r.int(1, 9),
    " " + r.int(0, 999) + " ",
    "",
    r.text("0123456789.,-e ", 10),
    "0x" + r.int(1, 99),
    "1200",
    "1199.99",
    "10000000",
    "10000000.01",
    "100000",
    "100000.01",
  ]);
}

describe("the form limits match the backend limits", () => {
  test("the shared input limits are the backend's limits", () => {
    expect(INPUT_LIMITS).toEqual(BACKEND);
  });

  test("any money the form accepts has at most 2 decimals and is inside the backend range, so it can never cause a 400 or 500", () => {
    forAll(30_000, (r) => ({ terms: r.pick(TERMS), field: r.pick(["amount", "annualIncome", "coBorrowerIncome", "monthlyDebts"] as const), value: numberText(r) }), ({ terms, field, value }) => {
      if (rulesFor(terms)[field](value) !== undefined) return;
      const v = value.trim();
      expect(CENTS.test(v)).toBe(true);
      const n = Number(v);
      const range = {
        amount: [terms.minAmount, terms.maxAmount],
        annualIncome: [BACKEND.minYearlyIncome, BACKEND.maxYearlyIncome],
        coBorrowerIncome: [0.01, BACKEND.maxYearlyIncome],
        monthlyDebts: [0, BACKEND.maxMonthlyDebts],
      }[field];
      expect(n).toBeGreaterThanOrEqual(range[0] ?? NaN);
      expect(n).toBeLessThanOrEqual(range[1] ?? NaN);
    });
  });

  test("any whole number the form accepts is an integer inside the backend range", () => {
    forAll(30_000, (r) => ({ terms: r.pick(TERMS), field: r.pick(["termMonths", "creditScore", "yearsEmployed"] as const), value: numberText(r) }), ({ terms, field, value }) => {
      if (rulesFor(terms)[field](value) !== undefined) return;
      const n = Number(value.trim());
      expect(Number.isInteger(n)).toBe(true);
      const range = { termMonths: [terms.minTermMonths, terms.maxTermMonths], creditScore: [300, 850], yearsEmployed: [0, 60] }[field];
      expect(n >= (range[0] ?? NaN) && n <= (range[1] ?? NaN)).toBe(true);
    });
  });

  test("any name or email the form accepts fits the backend columns", () => {
    forAll(20_000, (r) => ({ field: r.pick(["applicantName", "coBorrowerName", "email"] as const), value: r.pick([r.text("ab @.", 260), "a".repeat(r.int(110, 130)), "x".repeat(r.int(185, 200)) + "@mail.com", "  "]) }), ({ field, value }) => {
      if (rulesFor(TERMS[0] as TermsVersion)[field](value) !== undefined) return;
      const t = value.trim();
      expect(t.length).toBeGreaterThan(0);
      expect(t.length).toBeLessThanOrEqual(field === "email" ? BACKEND.emailMax : BACKEND.nameMax);
    });
  });
});

describe("the payload always carries the versions the form showed", () => {
  test("for any form values and shown versions, the payload names exactly those versions, and a closed toggle never sends a co-borrower", () => {
    forAll(10_000, (r) => {
      const values: FormValues = {
        applicantName: r.text("ab ", 10),
        email: r.text("a@.", 10),
        state: r.pick(["CA", "TX", ""]),
        annualIncome: numberText(r),
        amount: numberText(r),
        termMonths: numberText(r),
        creditScore: numberText(r),
        monthlyDebts: numberText(r),
        yearsEmployed: numberText(r),
        hasCoBorrower: r.next() < 0.5,
        coBorrowerName: r.text("ab ", 10),
        coBorrowerIncome: numberText(r),
      };
      const shown: Active = {
        policy: { version: r.pick(["P1", "P2"]), name: "", maxPaymentSharePercent: 45, approveFrom: 70, reviewFrom: 50 },
        terms: r.pick(TERMS),
      };
      return { values, shown };
    }, ({ values, shown }) => {
      const payload = toNewApplication(values, shown);
      expect(payload.policyVersion).toBe(shown.policy.version);
      expect(payload.termsVersion).toBe(shown.terms.version);
      if (!values.hasCoBorrower) expect(payload.coBorrower).toBeNull();
    });
  });
});
