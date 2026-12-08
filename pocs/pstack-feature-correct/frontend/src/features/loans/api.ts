import { http } from "../../shared/http";
import { list } from "../../shared/parse";
import { type NewLoan, parseLoan } from "./types";

export const loansApi = {
  list: () => http.get("/loans", (raw) => list(raw, parseLoan)),
  create: (input: NewLoan) => http.post("/loans", input, parseLoan),
  giveBack: (id: number) => http.post(`/loans/${id}/return`, {}, parseLoan),
};
