import type { TermsVersion } from "../versions/types";
import type { NewApplication } from "./types";

export type FormValues = {
  readonly applicantName: string;
  readonly email: string;
  readonly state: string;
  readonly annualIncome: string;
  readonly amount: string;
  readonly termMonths: string;
  readonly creditScore: string;
  readonly monthlyDebts: string;
  readonly yearsEmployed: string;
  readonly hasCoBorrower: boolean;
  readonly coBorrowerName: string;
  readonly coBorrowerIncome: string;
};

export type TextField = Exclude<keyof FormValues, "hasCoBorrower">;
type Rule = (value: string) => string | undefined;

const CENTS = /^\d+(\.\d{1,2})?$/;
const WHOLE = /^\d+$/;

function moneyIn(min: number, max: number, message: string): Rule {
  return (raw) => {
    const v = raw.trim();
    if (!CENTS.test(v)) return v === "" ? message : "Use a number with at most 2 decimals";
    const n = Number(v);
    return n < min || n > max ? message : undefined;
  };
}

function wholeIn(min: number, max: number, message: string): Rule {
  return (raw) => {
    const v = raw.trim();
    if (!WHOLE.test(v)) return v === "" ? message : "Use a whole number";
    const n = Number(v);
    return n < min || n > max ? message : undefined;
  };
}

function usd(n: number): string {
  return `$${n.toLocaleString("en-US")}`;
}

export function rulesFor(terms: TermsVersion): Readonly<Record<TextField, Rule>> {
  const positiveIncome = moneyIn(0.01, Number.MAX_SAFE_INTEGER, "Enter a yearly income before tax above 0");
  return {
    applicantName: (v) => (v.trim() === "" ? "Enter your full name" : undefined),
    email: (v) => (/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(v.trim()) ? undefined : "Enter an email like name@domain.com"),
    state: (v) => (/^[A-Z]{2}$/.test(v) ? undefined : "Pick the state you live in"),
    annualIncome: positiveIncome,
    amount: moneyIn(terms.minAmount, terms.maxAmount, `Borrow between ${usd(terms.minAmount)} and ${usd(terms.maxAmount)}`),
    termMonths: wholeIn(terms.minTermMonths, terms.maxTermMonths, `Pick ${terms.minTermMonths} to ${terms.maxTermMonths} months`),
    creditScore: wholeIn(300, 850, "Credit scores go from 300 to 850"),
    monthlyDebts: moneyIn(0, Number.MAX_SAFE_INTEGER, "Enter 0 if you have no other monthly debts"),
    yearsEmployed: wholeIn(0, 60, "Enter 0 to 60 years"),
    coBorrowerName: (v) => (v.trim() === "" ? "Enter the co-borrower's name" : undefined),
    coBorrowerIncome: positiveIncome,
  };
}

export function toNewApplication(v: FormValues): NewApplication {
  return {
    applicantName: v.applicantName.trim(),
    email: v.email.trim(),
    state: v.state,
    annualIncome: Number(v.annualIncome),
    amount: Number(v.amount),
    termMonths: Number(v.termMonths),
    creditScore: Number(v.creditScore),
    monthlyDebts: Number(v.monthlyDebts),
    yearsEmployed: Number(v.yearsEmployed),
    coBorrower: v.hasCoBorrower ? { name: v.coBorrowerName.trim(), annualIncome: Number(v.coBorrowerIncome) } : null,
  };
}

export const REVIEW_REASON = { min: 10, max: 300 } as const;

export function reviewReasonRule(v: string): string | undefined {
  const n = v.trim().length;
  if (n < REVIEW_REASON.min) return "Say why in at least 10 characters";
  if (n > REVIEW_REASON.max) return "Keep the reason under 300 characters";
  return undefined;
}
