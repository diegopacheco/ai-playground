import { bool, num, object, optionalText, text } from "../../shared/parse";

export type Loan = {
  readonly id: number;
  readonly bookId: number;
  readonly memberId: number;
  readonly loanedAt: string;
  readonly dueAt: string;
  readonly returnedAt: string | null;
  readonly active: boolean;
};
export type NewLoan = { readonly bookId: number; readonly memberId: number };

export function parseLoan(raw: unknown): Loan {
  const o = object(raw);
  return {
    id: num(o, "id"),
    bookId: num(o, "bookId"),
    memberId: num(o, "memberId"),
    loanedAt: text(o, "loanedAt"),
    dueAt: text(o, "dueAt"),
    returnedAt: optionalText(o, "returnedAt"),
    active: bool(o, "active"),
  };
}
