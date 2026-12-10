import { describe, expect, test } from "bun:test";
import { rules, toNewApplication } from "./validation";

describe("loan form rules match what the backend accepts, so users see the error before a round trip", () => {
  test("amount limits are inclusive at $1,000 and $100,000", () => {
    expect(rules.amount("999")).toBeDefined();
    expect(rules.amount("1000")).toBeUndefined();
    expect(rules.amount("100000")).toBeUndefined();
    expect(rules.amount("100001")).toBeDefined();
  });

  test("term must be whole months between 6 and 60", () => {
    expect(rules.termMonths("5")).toBeDefined();
    expect(rules.termMonths("6")).toBeUndefined();
    expect(rules.termMonths("60")).toBeUndefined();
    expect(rules.termMonths("61")).toBeDefined();
    expect(rules.termMonths("12.5")).toBe("Use whole months");
  });

  test("empty or zero income is refused because the decision divides by it", () => {
    expect(rules.annualIncome("")).toBeDefined();
    expect(rules.annualIncome("0")).toBeDefined();
    expect(rules.annualIncome("45000")).toBeUndefined();
  });

  test("email needs a domain with a dot, like the backend check", () => {
    expect(rules.email("ana")).toBeDefined();
    expect(rules.email("ana@bank")).toBeDefined();
    expect(rules.email("ana@bank.test")).toBeUndefined();
  });

  test("form text becomes the numbers the API expects", () => {
    expect(toNewApplication({ applicantName: " Ana ", email: " ana@bank.test ", annualIncome: "60000", amount: "10000", termMonths: "36" })).toEqual({
      applicantName: "Ana",
      email: "ana@bank.test",
      annualIncome: 60000,
      amount: 10000,
      termMonths: 36,
    });
  });
});
