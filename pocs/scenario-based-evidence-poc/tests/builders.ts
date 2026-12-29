import type { Note, NoteImage } from "../src/features/notes/types.ts";

export function aNote(fields: Partial<Note> = {}): Note {
  return { id: "n1", title: "Groceries", body: "", pinned: false, images: [], createdAt: 1, updatedAt: 1, ...fields };
}

export function anImage(fields: Partial<NoteImage> = {}): NoteImage {
  return { id: "i1", name: "lake.png", dataUrl: "data:image/png;base64,AAAA", ...fields };
}
