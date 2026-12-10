import { num, object, text } from "../../shared/parse";

export type UsState = { readonly code: string; readonly name: string; readonly ratePercent: number };

export function parseState(raw: unknown): UsState {
  const o = object(raw);
  return { code: text(o, "code"), name: text(o, "name"), ratePercent: num(o, "ratePercent") };
}
