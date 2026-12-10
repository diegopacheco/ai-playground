import { http } from "../../shared/http";
import { parseVersions, type SwitchVersions } from "./types";

export const versionsApi = {
  get: () => http.get("/versions", parseVersions),
  switchTo: (input: SwitchVersions) => http.put("/versions/active", input, parseVersions),
};
