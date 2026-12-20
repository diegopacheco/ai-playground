import { http } from "../../shared/http";
import { bool, nullable, num, obj, str } from "../../shared/parse";
import type { RattleCheck, RattleStatus, Sources } from "./types";

function parseCheck(raw: unknown): RattleCheck {
  const o = obj(raw, "rattle check");
  return { exitCode: num(o, "exitCode"), output: str(o, "output"), checkedAt: str(o, "checkedAt") };
}

export function parseStatus(raw: unknown): RattleStatus {
  const o = obj(raw, "rattle status");
  const container = str(o, "container");
  if (container !== "running" && container !== "stopped" && container !== "missing") throw new Error(`unknown container state ${container}`);
  return {
    container,
    startedAt: str(o, "startedAt"),
    compilerBuilt: bool(o, "compilerBuilt"),
    bootstrapExit: nullable(o.bootstrapExit, (v) => (typeof v === "number" ? v : 0)),
    logTail: str(o, "logTail"),
    check: nullable(o.check, parseCheck),
  };
}

function files(raw: unknown): Readonly<Record<string, string>> {
  const o = obj(raw, "files");
  return Object.fromEntries(Object.keys(o).map((k) => [k, str(o, k)]));
}

function parseSources(raw: unknown): Sources {
  const o = obj(raw, "sources");
  return { antt: files(o.antt), rattle: files(o.rattle) };
}

export const rattleApi = {
  status: () => http.get("/rattle", parseStatus),
  sources: () => http.get("/sources", parseSources),
};
