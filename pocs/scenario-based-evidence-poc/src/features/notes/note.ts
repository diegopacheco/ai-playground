import type { Note, NoteDraft, NoteImage } from "./types.ts";

const IMAGE_REFERENCE = /!\[[^\]]*\]\(image:([^)\s]+)\)/g;

export function newNote(id: string, now: number): Note {
  return { id, title: "", body: "", images: [], pinned: false, createdAt: now, updatedAt: now };
}

export function applyDraft(note: Note, draft: NoteDraft, now: number): Note {
  return { ...note, ...draft, updatedAt: now };
}

export function titleOf(note: Pick<Note, "title">): string {
  return note.title.trim() || "Untitled note";
}

export function sortNotes(notes: readonly Note[]): Note[] {
  return notes.toSorted((a, b) => Number(b.pinned) - Number(a.pinned) || b.updatedAt - a.updatedAt);
}

function imageReference(image: NoteImage): string {
  return `![${image.name.replace(/[[\]]/g, " ").trim()}](image:${image.id})`;
}

export function insertImages(draft: NoteDraft, images: readonly NoteImage[], at: number): NoteDraft {
  const before = draft.body.slice(0, at);
  const after = draft.body.slice(at);
  const references = images.map(imageReference).join("\n");
  const lead = before === "" || before.endsWith("\n") ? "" : "\n";
  const tail = after.startsWith("\n") ? "" : "\n";
  return { ...draft, body: before + lead + references + tail + after, images: [...draft.images, ...images] };
}

export function removeImage(draft: NoteDraft, imageId: string): NoteDraft {
  return {
    ...draft,
    body: draft.body.replace(IMAGE_REFERENCE, (reference, id: string) => (id === imageId ? "" : reference)),
    images: draft.images.filter((image) => image.id !== imageId),
  };
}

export function inlineImages(note: NoteDraft): string {
  const urls = new Map(note.images.map((image) => [image.id, image.dataUrl]));
  return note.body.replace(IMAGE_REFERENCE, (reference, id: string) => reference.replace(`image:${id}`, urls.get(id) ?? `image:${id}`));
}
