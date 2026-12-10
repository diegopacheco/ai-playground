import { describe, expect, test } from "bun:test";
import { parseApplication, statusLabel } from "./types";

const factors = [
  { name: "Credit score", points: 29, maxPoints: 40, detail: "credit score 700" },
  { name: "Debt to income", points: 30, maxPoints: 30, detail: "4.2%" },
  { name: "Job stability", points: 10, maxPoints: 15, detail: "3 years" },
  { name: "Loan term", points: 5, maxPoints: 10, detail: "36 months" },
  { name: "Co-borrower", points: 0, maxPoints: 5, detail: "no co-borrower" },
];

const valid = {
  id: 7,
  applicantName: "Ana",
  email: "ana@bank.test",
  state: "TX",
  stateTaxPercent: 0,
  annualIncome: 90000,
  coBorrowerName: null,
  coBorrowerIncome: null,
  amount: 10000,
  termMonths: 36,
  creditScore: 700,
  monthlyDebts: 0,
  yearsEmployed: 3,
  policyVersion: "P1",
  termsVersion: "T1",
  annualRatePercent: 9,
  monthlyPayment: 318,
  netMonthlyIncome: 7500,
  paymentSharePercent: 4.2,
  debtToIncomePercent: 4.2,
  score: 74,
  status: "IN_REVIEW",
  reason: "repayment score 74 of 100 is 70 or more (policy P1)",
  decidedBy: null,
  reviewNote: null,
  createdAt: "2026-12-09T10:00:00Z",
  decidedAt: null,
  factors,
};

describe("API payloads are checked before the admin trusts the explanation", () => {
  test("a valid application parses with its factors and an open decision", () => {
    const app = parseApplication(valid);
    expect(app.factors).toHaveLength(5);
    expect(app.coBorrowerIncome).toBeNull();
    expect(statusLabel(app.status)).toBe("In review");
  });

  test("a score that does not add up to its factors is refused so the why page cannot contradict itself", () => {
    expect(() => parseApplication({ ...valid, score: 75 })).toThrow("score 75 does not match its factors (74)");
  });

  test("a factor with more points than its maximum is refused", () => {
    const bad = [{ ...factors[0], points: 41 }, ...factors.slice(1)];
    expect(() => parseApplication({ ...valid, factors: bad, score: 86 })).toThrow("outside 0 to 40");
  });

  test("an unknown status is refused so review buttons never show for a state the UI does not understand", () => {
    expect(() => parseApplication({ ...valid, status: "PENDING" })).toThrow("unknown status PENDING");
  });

  test("money sent as text is refused", () => {
    expect(() => parseApplication({ ...valid, monthlyPayment: "318" })).toThrow("monthlyPayment must be a number");
    expect(() => parseApplication({ ...valid, coBorrowerIncome: "1" })).toThrow("coBorrowerIncome must be a number");
  });

  test("missing factors are refused", () => {
    expect(() => parseApplication({ ...valid, factors: undefined })).toThrow("expected a list");
  });
});
