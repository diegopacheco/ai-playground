import type { ExportFile } from "./exporting.ts";
import type { Note, NoteImage } from "./types.ts";

const FORMAT = "personal-notes-backup";

export class BackupError extends Error {}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseImage(raw: unknown): NoteImage {
  if (isRecord(raw) && typeof raw.id === "string" && typeof raw.name === "string" && typeof raw.dataUrl === "string" && raw.dataUrl.startsWith("data:image/")) {
    return { id: raw.id, name: raw.name, dataUrl: raw.dataUrl };
  }
  throw new BackupError("The backup has an image that cannot be read.");
}

export function parseNote(raw: unknown): Note {
  if (
    isRecord(raw) &&
    typeof raw.id === "string" &&
    typeof raw.title === "string" &&
    typeof raw.body === "string" &&
    typeof raw.pinned === "boolean" &&
    typeof raw.createdAt === "number" &&
    typeof raw.updatedAt === "number" &&
    Array.isArray(raw.images)
  ) {
    const { id, title, body, pinned, createdAt, updatedAt } = raw;
    return { id, title, body, pinned, createdAt, updatedAt, images: raw.images.map(parseImage) };
  }
  throw new BackupError("The backup has a note that cannot be read.");
}

function localDate(date: Date): string {
  return [date.getFullYear(), date.getMonth() + 1, date.getDate()].map((part) => String(part).padStart(2, "0")).join("-");
}

export function exportBackup(notes: readonly Note[], now: Date): ExportFile {
  return {
    name: `personal-notes-${localDate(now)}.json`,
    type: "application/json",
    content: JSON.stringify({ format: FORMAT, version: 1, notes }, null, 2),
  };
}

function parseJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    throw new BackupError("This file is not a Personal Notes backup.");
  }
}

export function parseBackup(text: string): Note[] {
  const raw = parseJson(text);
  if (!isRecord(raw) || raw.format !== FORMAT || !Array.isArray(raw.notes)) {
    throw new BackupError("This file is not a Personal Notes backup.");
  }
  return raw.notes.map(parseNote);
}

export function notesToImport(current: readonly Note[], imported: readonly Note[]): Note[] {
  const updatedAt = new Map(current.map((note) => [note.id, note.updatedAt]));
  return imported.filter((note) => note.updatedAt > (updatedAt.get(note.id) ?? -1));
}
