import { http } from "../../shared/http";
import { list } from "../../shared/parse";
import { type NewMember, parseMember } from "./types";

export const membersApi = {
  list: () => http.get("/members", (raw) => list(raw, parseMember)),
  create: (input: NewMember) => http.post("/members", input, parseMember),
};
