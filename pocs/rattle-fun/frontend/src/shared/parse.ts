import { ApiError } from "./http";

export type Obj = Readonly<Record<string, unknown>>;

function fail(what: string): never {
  throw new ApiError(422, `invalid payload: ${what}`);
}

export function obj(v: unknown, what: string): Obj {
  if (typeof v !== "object" || v === null || Array.isArray(v)) fail(what);
  return { ...v };
}

export function str(o: Obj, key: string): string {
  const v = o[key];
  return typeof v === "string" ? v : fail(key);
}

export function num(o: Obj, key: string): number {
  const v = o[key];
  return typeof v === "number" ? v : fail(key);
}

export function bool(o: Obj, key: string): boolean {
  const v = o[key];
  return typeof v === "boolean" ? v : fail(key);
}

export function arr<T>(o: Obj, key: string, item: (v: unknown) => T): readonly T[] {
  const v = o[key];
  return Array.isArray(v) ? v.map(item) : fail(key);
}

export function strings(o: Obj, key: string): readonly string[] {
  return arr(o, key, (v) => (typeof v === "string" ? v : fail(key)));
}

export function nullable<T>(v: unknown, parse: (v: unknown) => T): T | null {
  return v === null || v === undefined ? null : parse(v);
}
