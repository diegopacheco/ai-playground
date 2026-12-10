import { http } from "../../shared/http";
import { list } from "../../shared/parse";
import { parseState } from "./types";

export const statesApi = {
  list: () => http.get("/states", (raw) => list(raw, parseState)),
};
