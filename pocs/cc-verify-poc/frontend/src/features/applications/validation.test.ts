import { describe, expect, test } from "bun:test";
import type { Active, TermsVersion } from "../versions/types";
import { type FormValues, reviewReasonRule, rulesFor, toNewApplication } from "./validation";

const T1: TermsVersion = { version: "T1", name: "std", annualRatePercent: 9, minAmount: 1000, maxAmount: 100000, minTermMonths: 6, maxTermMonths: 60 };
const T2: TermsVersion = { version: "T2", name: "low", annualRatePercent: 7.5, minAmount: 1000, maxAmount: 150000, minTermMonths: 6, maxTermMonths: 72 };

const SHOWN: Active = {
  policy: { version: "P2", name: "", maxPaymentSharePercent: 40, approveFrom: 75, reviewFrom: 60 },
  terms: { version: "T2", name: "", annualRatePercent: 7.5, minAmount: 1000, maxAmount: 150000, minTermMonths: 6, maxTermMonths: 72 },
};

const filled: FormValues = {
  applicantName: " Ana ",
  email: " ana@bank.test ",
  state: "CA",
  annualIncome: "60000",
  amount: "10000",
  termMonths: "36",
  creditScore: "720",
  monthlyDebts: "250.50",
  yearsEmployed: "3",
  hasCoBorrower: false,
  coBorrowerName: "Bo",
  coBorrowerIncome: "40000",
};

describe("form limits follow the active terms version, so switching versions never leaves the UI stricter or looser than the API", () => {
  test("T1 caps the amount at 100,000 and the term at 60 months, inclusive", () => {
    const r = rulesFor(T1);
    expect(r.amount("1000")).toBeUndefined();
    expect(r.amount("999.99")).toBe("Borrow between $1,000 and $100,000");
    expect(r.amount("100000")).toBeUndefined();
    expect(r.amount("100000.01")).toBeDefined();
    expect(r.termMonths("60")).toBeUndefined();
    expect(r.termMonths("61")).toBe("Pick 6 to 60 months");
  });

  test("the same input that T1 refuses is fine under T2", () => {
    const r = rulesFor(T2);
    expect(r.amount("150000")).toBeUndefined();
    expect(r.termMonths("72")).toBeUndefined();
    expect(rulesFor(T1).amount("150000")).toBeDefined();
  });
});

describe("numbers are refused in the same shapes the API refuses them", () => {
  const r = rulesFor(T1);

  test("money allows at most 2 decimals because the API stores cents", () => {
    expect(r.amount("1000.5")).toBeUndefined();
    expect(r.amount("1000.55")).toBeUndefined();
    expect(r.amount("1000.555")).toBe("Use a number with at most 2 decimals");
    expect(r.monthlyDebts("0.001")).toBe("Use a number with at most 2 decimals");
  });

  test("negative, scientific and empty numbers never reach the API", () => {
    expect(r.amount("-5000")).toBeDefined();
    expect(r.amount("1e4")).toBeDefined();
    expect(r.amount(" ")).toBeDefined();
    expect(r.monthlyDebts("-1")).toBeDefined();
    expect(r.annualIncome("0")).toBeDefined();
    expect(r.annualIncome("1199.99")).toBeDefined();
    expect(r.annualIncome("1200")).toBeUndefined();
  });

  test("months, credit score and job years must be whole numbers in range", () => {
    expect(r.termMonths("12.5")).toBe("Use a whole number");
    expect(r.creditScore("299")).toBeDefined();
    expect(r.creditScore("300")).toBeUndefined();
    expect(r.creditScore("850")).toBeUndefined();
    expect(r.creditScore("851")).toBeDefined();
    expect(r.creditScore("700.5")).toBe("Use a whole number");
    expect(r.yearsEmployed("0")).toBeUndefined();
    expect(r.yearsEmployed("60")).toBeUndefined();
    expect(r.yearsEmployed("61")).toBeDefined();
  });

  test("state must be a picked two letter code and email needs a dotted domain", () => {
    expect(r.state("")).toBe("Pick the state you live in");
    expect(r.state("ca")).toBeDefined();
    expect(r.state("CA")).toBeUndefined();
    expect(r.email("ana@bank")).toBeDefined();
    expect(r.email("a b@bank.test")).toBeDefined();
    expect(r.email("ana@bank.test")).toBeUndefined();
  });

  test("co-borrower needs a name and an income above 0", () => {
    expect(r.coBorrowerName("  ")).toBeDefined();
    expect(r.coBorrowerIncome("0")).toBeDefined();
    expect(r.coBorrowerIncome("40000")).toBeUndefined();
  });
});

describe("form to API payload", () => {
  test("text is trimmed and numbers are converted", () => {
    expect(toNewApplication(filled, SHOWN)).toEqual({
      policyVersion: "P2",
      termsVersion: "T2",
      applicantName: "Ana",
      email: "ana@bank.test",
      state: "CA",
      annualIncome: 60000,
      amount: 10000,
      termMonths: 36,
      creditScore: 720,
      monthlyDebts: 250.5,
      yearsEmployed: 3,
      coBorrower: null,
    });
  });

  test("co-borrower fields typed and then hidden are not sent, so a closed toggle never adds income", () => {
    expect(toNewApplication({ ...filled, hasCoBorrower: false }, SHOWN).coBorrower).toBeNull();
    expect(toNewApplication({ ...filled, hasCoBorrower: true, coBorrowerName: " Bo " }, SHOWN).coBorrower).toEqual({ name: "Bo", annualIncome: 40000 });
  });
});

describe("a reviewer must say why", () => {
  test("reason length is 10 to 300 characters after trimming, the same as the API", () => {
    expect(reviewReasonRule("")).toBeDefined();
    expect(reviewReasonRule("   too short   ")).toBeDefined();
    expect(reviewReasonRule("ten chars!")).toBeUndefined();
    expect(reviewReasonRule("x".repeat(300))).toBeUndefined();
    expect(reviewReasonRule("x".repeat(301))).toBeDefined();
  });
});
