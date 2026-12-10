import { type Json, list, num, object, optionalNum, optionalText, text } from "../../shared/parse";
import { ApiError } from "../../shared/http";

export const STATUSES = ["APPROVED", "IN_REVIEW", "REJECTED"] as const;
export type Status = (typeof STATUSES)[number];

export type Factor = { readonly name: string; readonly points: number; readonly maxPoints: number; readonly detail: string };

export type Application = {
  readonly id: number;
  readonly applicantName: string;
  readonly email: string;
  readonly state: string;
  readonly stateTaxPercent: number;
  readonly annualIncome: number;
  readonly coBorrowerName: string | null;
  readonly coBorrowerIncome: number | null;
  readonly amount: number;
  readonly termMonths: number;
  readonly creditScore: number;
  readonly monthlyDebts: number;
  readonly yearsEmployed: number;
  readonly policyVersion: string;
  readonly termsVersion: string;
  readonly annualRatePercent: number;
  readonly monthlyPayment: number;
  readonly netMonthlyIncome: number;
  readonly paymentSharePercent: number;
  readonly debtToIncomePercent: number;
  readonly score: number;
  readonly status: Status;
  readonly reason: string;
  readonly decidedBy: string | null;
  readonly reviewNote: string | null;
  readonly createdAt: string;
  readonly decidedAt: string | null;
  readonly factors: readonly Factor[];
};

export type NewApplication = {
  readonly applicantName: string;
  readonly email: string;
  readonly state: string;
  readonly annualIncome: number;
  readonly amount: number;
  readonly termMonths: number;
  readonly creditScore: number;
  readonly monthlyDebts: number;
  readonly yearsEmployed: number;
  readonly coBorrower: { readonly name: string; readonly annualIncome: number } | null;
  readonly policyVersion: string;
  readonly termsVersion: string;
};

export type Review = { readonly id: number; readonly action: "approve" | "reject"; readonly reason: string };

function isStatus(value: string): value is Status {
  return STATUSES.some((s) => s === value);
}

function status(o: Json): Status {
  const value = text(o, "status");
  if (isStatus(value)) return value;
  throw new ApiError(422, `unknown status ${value}`);
}

function parseFactor(raw: unknown): Factor {
  const o = object(raw);
  const factor = { name: text(o, "name"), points: num(o, "points"), maxPoints: num(o, "maxPoints"), detail: text(o, "detail") };
  if (factor.points < 0 || factor.points > factor.maxPoints) throw new ApiError(422, `factor ${factor.name} has points outside 0 to ${factor.maxPoints}`);
  return factor;
}

export function parseApplication(raw: unknown): Application {
  const o = object(raw);
  const factors = list(o["factors"], parseFactor);
  const score = num(o, "score");
  const sum = factors.reduce((s, f) => s + f.points, 0);
  if (sum !== score) throw new ApiError(422, `score ${score} does not match its factors (${sum})`);
  return {
    id: num(o, "id"),
    applicantName: text(o, "applicantName"),
    email: text(o, "email"),
    state: text(o, "state"),
    stateTaxPercent: num(o, "stateTaxPercent"),
    annualIncome: num(o, "annualIncome"),
    coBorrowerName: optionalText(o, "coBorrowerName"),
    coBorrowerIncome: optionalNum(o, "coBorrowerIncome"),
    amount: num(o, "amount"),
    termMonths: num(o, "termMonths"),
    creditScore: num(o, "creditScore"),
    monthlyDebts: num(o, "monthlyDebts"),
    yearsEmployed: num(o, "yearsEmployed"),
    policyVersion: text(o, "policyVersion"),
    termsVersion: text(o, "termsVersion"),
    annualRatePercent: num(o, "annualRatePercent"),
    monthlyPayment: num(o, "monthlyPayment"),
    netMonthlyIncome: num(o, "netMonthlyIncome"),
    paymentSharePercent: num(o, "paymentSharePercent"),
    debtToIncomePercent: num(o, "debtToIncomePercent"),
    score,
    status: status(o),
    reason: text(o, "reason"),
    decidedBy: optionalText(o, "decidedBy"),
    reviewNote: optionalText(o, "reviewNote"),
    createdAt: text(o, "createdAt"),
    decidedAt: optionalText(o, "decidedAt"),
    factors,
  };
}

export function statusLabel(s: Status): string {
  switch (s) {
    case "APPROVED":
      return "Approved";
    case "IN_REVIEW":
      return "In review";
    case "REJECTED":
      return "Rejected";
    default: {
      const unreachable: never = s;
      return unreachable;
    }
  }
}

export function money(value: number): string {
  return value.toLocaleString("en-US", { style: "currency", currency: "USD" });
}
