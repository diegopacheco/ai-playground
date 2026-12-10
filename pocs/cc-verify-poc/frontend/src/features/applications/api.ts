import { http } from "../../shared/http";
import { list } from "../../shared/parse";
import { type NewApplication, parseApplication } from "./types";

export const applicationsApi = {
  list: () => http.get("/applications", (raw) => list(raw, parseApplication)),
  submit: (input: NewApplication) => http.post("/applications", input, parseApplication),
  approve: (id: number) => http.post(`/applications/${id}/approve`, {}, parseApplication),
  reject: (id: number) => http.post(`/applications/${id}/reject`, {}, parseApplication),
};
