import { logger } from "../../logger.ts";

export type UnsavedText = { readonly title: string; readonly body: string; readonly at: number };

const PREFIX = "personal-notes.unsaved.";

function parseUnsaved(text: string): UnsavedText {
  const raw: unknown = JSON.parse(text);
  if (typeof raw === "object" && raw !== null && "title" in raw && typeof raw.title === "string" && "body" in raw && typeof raw.body === "string" && "at" in raw && typeof raw.at === "number") {
    return { title: raw.title, body: raw.body, at: raw.at };
  }
  throw new Error("The unsaved text cannot be read.");
}

export function keepUnsaved(id: string, { title, body, at }: UnsavedText): void {
  try {
    localStorage.setItem(PREFIX + id, JSON.stringify({ title, body, at }));
  } catch (error) {
    logger.warn("unsaved copy failed", { message: String(error) });
  }
}

export function dropUnsaved(id: string, savedAt: number): void {
  const text = localStorage.getItem(PREFIX + id);
  if (text !== null && parseUnsaved(text).at <= savedAt) localStorage.removeItem(PREFIX + id);
}

export function listUnsaved(): (UnsavedText & { readonly id: string })[] {
  return Object.keys(localStorage)
    .filter((key) => key.startsWith(PREFIX))
    .map((key) => ({ id: key.slice(PREFIX.length), ...parseUnsaved(localStorage.getItem(key) ?? "") }));
}
