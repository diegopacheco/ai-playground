import { describe, expect, test } from "bun:test";
import { parseApplication, statusLabel } from "./types";

const valid = {
  id: 7,
  applicantName: "Ana",
  email: "ana@bank.test",
  annualIncome: 60000,
  amount: 10000,
  termMonths: 36,
  monthlyPayment: 318,
  status: "IN_REVIEW",
  reason: "payment is 35.0% of monthly income",
  createdAt: "2026-12-09T10:00:00Z",
  decidedAt: null,
};

describe("API payloads are checked before the UI trusts them", () => {
  test("a valid application parses with an open decision time", () => {
    const app = parseApplication(valid);
    expect(app.status).toBe("IN_REVIEW");
    expect(app.decidedAt).toBeNull();
    expect(statusLabel(app.status)).toBe("In review");
  });

  test("an unknown status is refused so the review buttons never show for a state the UI does not understand", () => {
    expect(() => parseApplication({ ...valid, status: "PENDING" })).toThrow("unknown status PENDING");
  });

  test("a payment sent as text is refused so money is never shown from a bad payload", () => {
    expect(() => parseApplication({ ...valid, monthlyPayment: "318" })).toThrow("monthlyPayment must be a number");
  });
});
