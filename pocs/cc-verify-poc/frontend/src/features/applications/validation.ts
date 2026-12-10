export const LIMITS = { minAmount: 1000, maxAmount: 100000, minTerm: 6, maxTerm: 60 } as const;

export type FormValues = {
  readonly applicantName: string;
  readonly email: string;
  readonly annualIncome: string;
  readonly amount: string;
  readonly termMonths: string;
};

function numberIn(raw: string, min: number, max: number, message: string): string | undefined {
  const value = Number(raw);
  if (raw.trim() === "" || !Number.isFinite(value) || value < min || value > max) return message;
  return undefined;
}

export const rules = {
  applicantName: (v: string) => (v.trim() === "" ? "Enter your full name" : undefined),
  email: (v: string) => (/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(v.trim()) ? undefined : "Enter an email like name@domain.com"),
  annualIncome: (v: string) => numberIn(v, 1, Number.MAX_SAFE_INTEGER, "Enter your yearly income before tax"),
  amount: (v: string) => numberIn(v, LIMITS.minAmount, LIMITS.maxAmount, "Borrow between $1,000 and $100,000"),
  termMonths: (v: string) =>
    numberIn(v, LIMITS.minTerm, LIMITS.maxTerm, "Pick a term between 6 and 60 months") ??
    (Number.isInteger(Number(v)) ? undefined : "Use whole months"),
} as const;

export function toNewApplication(v: FormValues) {
  return {
    applicantName: v.applicantName.trim(),
    email: v.email.trim(),
    annualIncome: Number(v.annualIncome),
    amount: Number(v.amount),
    termMonths: Number(v.termMonths),
  } as const;
}
