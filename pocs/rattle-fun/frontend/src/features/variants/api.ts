import { http } from "../../shared/http";
import { bool, num, obj, str, strings } from "../../shared/parse";
import type { VariantResult } from "./types";

export function parseVariant(raw: unknown): VariantResult {
  const o = obj(raw, "variant");
  return {
    id: str(o, "id"),
    title: str(o, "title"),
    bug: str(o, "bug"),
    find: str(o, "find"),
    replace: str(o, "replace"),
    mustBreak: strings(o, "mustBreak"),
    refused: bool(o, "refused"),
    broken: strings(o, "broken"),
    expectedBroken: bool(o, "expectedBroken"),
    firstError: str(o, "firstError"),
    ms: num(o, "ms"),
  };
}

function parseVariants(raw: unknown): readonly VariantResult[] {
  if (!Array.isArray(raw)) throw new Error("variants must be a list");
  return raw.map(parseVariant);
}

export const variantsApi = {
  run: () => http.get("/variants", parseVariants),
};
