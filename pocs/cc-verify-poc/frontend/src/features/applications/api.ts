import { http } from "../../shared/http";
import { list } from "../../shared/parse";
import { type NewApplication, parseApplication, type Review } from "./types";

export const applicationsApi = {
  list: () => http.get("/applications", (raw) => list(raw, parseApplication)),
  get: (id: number) => http.get(`/applications/${id}`, parseApplication),
  submit: (input: NewApplication) => http.post("/applications", input, parseApplication),
  review: ({ id, action, reason }: Review) => http.post(`/applications/${id}/${action}`, { reason }, parseApplication),
};
