import { config } from "../../config.ts";
import { notesToImport, parseNote } from "./backup.ts";
import { applyDraft, newNote } from "./note.ts";
import type { Note, NoteDraft } from "./types.ts";
import { dropUnsaved, keepUnsaved, listUnsaved } from "./unsaved.ts";

const STORE = "notes";

let opening: Promise<IDBDatabase> | undefined;

function openDatabase(): Promise<IDBDatabase> {
  opening ??= new Promise((resolve, reject) => {
    const request = indexedDB.open(config.databaseName, 1);
    request.onupgradeneeded = () => request.result.createObjectStore(STORE, { keyPath: "id" });
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  return opening;
}

function settle<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function transact<T>(mode: IDBTransactionMode, work: (store: IDBObjectStore) => Promise<T>): Promise<T> {
  const transaction = (await openDatabase()).transaction(STORE, mode);
  const done = new Promise<void>((resolve, reject) => {
    transaction.oncomplete = () => resolve();
    transaction.onabort = () => reject(transaction.error);
  });
  const [result] = await Promise.all([work(transaction.objectStore(STORE)), done]);
  return result;
}

async function readAll(store: IDBObjectStore): Promise<Note[]> {
  const rows: unknown[] = await settle(store.getAll());
  return rows.map(parseNote);
}

function change(id: string, update: (note: Note) => Note): Promise<void> {
  return transact("readwrite", async (store) => {
    const note = parseNote(await settle(store.get(id)));
    await settle(store.put(update(note)));
  });
}

let recovering: Promise<void> | undefined;

async function recoverUnsaved(): Promise<void> {
  for (const { id, title, body, at } of listUnsaved()) {
    await transact("readwrite", async (store) => {
      const raw: unknown = await settle(store.get(id));
      if (raw === undefined) return;
      const note = parseNote(raw);
      if (at >= note.updatedAt) await settle(store.put(applyDraft(note, { title, body, images: note.images }, at)));
    });
    dropUnsaved(id, at);
  }
}

async function saveDraft(id: string, draft: NoteDraft): Promise<void> {
  const now = Date.now();
  keepUnsaved(id, { title: draft.title, body: draft.body, at: now });
  await change(id, (note) => applyDraft(note, draft, now));
  dropUnsaved(id, now);
}

export const notesApi = {
  list: async (): Promise<Note[]> => {
    recovering ??= recoverUnsaved();
    await recovering;
    return transact("readonly", readAll);
  },
  create: async (): Promise<Note> => {
    const note = newNote(crypto.randomUUID(), Date.now());
    await notesApi.put(note);
    return note;
  },
  put: (note: Note) =>
    transact("readwrite", async (store) => {
      await settle(store.put(note));
    }),
  saveDraft,
  setPinned: (id: string, pinned: boolean) => change(id, (note) => ({ ...note, pinned })),
  remove: (id: string) => transact("readwrite", (store) => settle(store.delete(id))),
  importAll: (imported: readonly Note[]) =>
    transact("readwrite", async (store) => {
      const accepted = notesToImport(await readAll(store), imported);
      await Promise.all(accepted.map((note) => settle(store.put(note))));
      return accepted.length;
    }),
};
