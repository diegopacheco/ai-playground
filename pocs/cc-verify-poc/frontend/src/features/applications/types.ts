import { type Json, num, object, optionalText, text } from "../../shared/parse";
import { ApiError } from "../../shared/http";

export const STATUSES = ["APPROVED", "IN_REVIEW", "REJECTED"] as const;
export type Status = (typeof STATUSES)[number];

export type Application = {
  readonly id: number;
  readonly applicantName: string;
  readonly email: string;
  readonly annualIncome: number;
  readonly amount: number;
  readonly termMonths: number;
  readonly monthlyPayment: number;
  readonly status: Status;
  readonly reason: string;
  readonly createdAt: string;
  readonly decidedAt: string | null;
};

export type NewApplication = {
  readonly applicantName: string;
  readonly email: string;
  readonly annualIncome: number;
  readonly amount: number;
  readonly termMonths: number;
};

function isStatus(value: string): value is Status {
  return STATUSES.some((s) => s === value);
}

function status(o: Json): Status {
  const value = text(o, "status");
  if (isStatus(value)) return value;
  throw new ApiError(422, `unknown status ${value}`);
}

export function parseApplication(raw: unknown): Application {
  const o = object(raw);
  return {
    id: num(o, "id"),
    applicantName: text(o, "applicantName"),
    email: text(o, "email"),
    annualIncome: num(o, "annualIncome"),
    amount: num(o, "amount"),
    termMonths: num(o, "termMonths"),
    monthlyPayment: num(o, "monthlyPayment"),
    status: status(o),
    reason: text(o, "reason"),
    createdAt: text(o, "createdAt"),
    decidedAt: optionalText(o, "decidedAt"),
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
