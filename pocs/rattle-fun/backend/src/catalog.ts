import { join } from "node:path";
import { config } from "./config";

export type GuaranteeInfo = { readonly name: string; readonly title: string; readonly plain: string; readonly why: string };
export type Variant = { readonly id: string; readonly title: string; readonly bug: string; readonly find: string; readonly replace: string; readonly mustBreak: readonly string[] };

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function text(o: Record<string, unknown>, key: string): string {
  const v = o[key];
  if (typeof v !== "string") throw new Error(`catalog entry has no ${key}`);
  return v;
}

function parseGuarantee(raw: unknown): GuaranteeInfo {
  if (!isRecord(raw)) throw new Error("invalid guarantee entry");
  return { name: text(raw, "name"), title: text(raw, "title"), plain: text(raw, "plain"), why: text(raw, "why") };
}

function parseVariant(raw: unknown): Variant {
  if (!isRecord(raw) || !Array.isArray(raw.mustBreak)) throw new Error("invalid variant entry");
  return {
    id: text(raw, "id"),
    title: text(raw, "title"),
    bug: text(raw, "bug"),
    find: text(raw, "find"),
    replace: text(raw, "replace"),
    mustBreak: raw.mustBreak.filter((x): x is string => typeof x === "string"),
  };
}

async function list<T>(file: string, parse: (raw: unknown) => T): Promise<readonly T[]> {
  const raw: unknown = await Bun.file(join(config.proofDir, file)).json();
  if (!Array.isArray(raw)) throw new Error(`${file} is not a list`);
  return raw.map(parse);
}

export const loadGuarantees = () => list("guarantees.json", parseGuarantee);
export const loadVariants = () => list("variants.json", parseVariant);
