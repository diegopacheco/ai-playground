import { ApiError } from "./http";

export type Json = Readonly<Record<string, unknown>>;

function fail(message: string): never {
  throw new ApiError(422, message);
}

export function object(raw: unknown): Json {
  if (typeof raw === "object" && raw !== null && !Array.isArray(raw)) return Object.fromEntries(Object.entries(raw));
  return fail("expected an object");
}

export function list<T>(raw: unknown, item: (raw: unknown) => T): readonly T[] {
  if (!Array.isArray(raw)) return fail("expected a list");
  return raw.map(item);
}

export function text(o: Json, key: string): string {
  const value = o[key];
  return typeof value === "string" ? value : fail(`${key} must be text`);
}

export function optionalText(o: Json, key: string): string | null {
  const value = o[key];
  if (value === null || value === undefined) return null;
  return typeof value === "string" ? value : fail(`${key} must be text`);
}

export function num(o: Json, key: string): number {
  const value = o[key];
  return typeof value === "number" ? value : fail(`${key} must be a number`);
}

export function optionalNum(o: Json, key: string): number | null {
  const value = o[key];
  if (value === null || value === undefined) return null;
  return typeof value === "number" ? value : fail(`${key} must be a number`);
}

export function bool(o: Json, key: string): boolean {
  const value = o[key];
  return typeof value === "boolean" ? value : fail(`${key} must be true or false`);
}
