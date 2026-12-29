import { Link, useNavigate } from "@tanstack/react-router";
import { type ChangeEvent, type MouseEvent, useState } from "react";
import { useToast } from "../../../components/toast.tsx";
import { exportBackup, parseBackup } from "../backup.ts";
import { download } from "../files.ts";
import { useCreateNote, useImportNotes, useNotes } from "../hooks.ts";
import { titleOf } from "../note.ts";
import { searchNotes, snippetOf } from "../search.ts";
import type { Note } from "../types.ts";
import { Highlight } from "./highlight.tsx";

const dateFormat = new Intl.DateTimeFormat("en", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });

function countLabel(count: number): string {
  return count === 1 ? "1 note" : `${count} notes`;
}

function NoteItem({ note, query }: { readonly note: Note; readonly query: string }) {
  const image = note.images[0];
  return (
    <li>
      <Link to="/notes/$noteId" params={{ noteId: note.id }} className="note-item">
        <span className="note-item-text">
          <strong>
            {note.pinned && <span className="pin-dot" role="img" aria-label="Pinned" />}
            <Highlight text={titleOf(note)} query={query} />
          </strong>
          <span className="snippet">
            <Highlight text={snippetOf(note.body, query)} query={query} />
          </span>
          <time dateTime={new Date(note.updatedAt).toISOString()}>{dateFormat.format(note.updatedAt)}</time>
        </span>
        {image && <img src={image.dataUrl} alt="" />}
      </Link>
    </li>
  );
}

export function Sidebar() {
  const [query, setQuery] = useState("");
  const { data: notes, isPending } = useNotes();
  const create = useCreateNote();
  const importNotes = useImportNotes();
  const navigate = useNavigate();
  const toast = useToast();
  const all = notes ?? [];
  const found = searchNotes(all, query);

  const createNote = async (event: MouseEvent) => {
    if (event.detail > 1) return;
    setQuery("");
    const note = await create.mutateAsync(undefined);
    await navigate({ to: "/notes/$noteId", params: { noteId: note.id } });
  };

  const importBackup = async (event: ChangeEvent<HTMLInputElement>) => {
    const input = event.currentTarget;
    const file = input.files?.[0];
    if (!file) return;
    try {
      const added = await importNotes.mutateAsync(parseBackup(await file.text()));
      toast({ message: `Imported ${countLabel(added)}.` });
    } catch (error) {
      toast({ message: error instanceof Error ? error.message : "Import failed.", tone: "error" });
    }
    input.value = "";
  };

  return (
    <aside className="sidebar" aria-label="Notes">
      <header>
        <Link to="/" className="brand">
          <img src="/logo.svg" alt="" />
          Personal Notes
        </Link>
        <button className="primary" onClick={createNote}>
          New note
        </button>
      </header>
      <input type="search" className="search" placeholder="Search notes" aria-label="Search notes" value={query} onChange={(event) => setQuery(event.target.value)} />
      <p className="count" aria-live="polite">
        {isPending ? "Loading notes" : query.trim() ? `${found.length} of ${countLabel(all.length)}` : countLabel(all.length)}
      </p>
      <ul className="note-list">
        {isPending && [1, 2, 3].map((row) => <li key={row} className="skeleton" />)}
        {found.map((note) => (
          <NoteItem key={note.id} note={note} query={query} />
        ))}
        {!isPending && all.length === 0 && <li className="empty">No notes yet. Press New note to write the first one.</li>}
        {all.length > 0 && found.length === 0 && <li className="empty">No note has these words.</li>}
      </ul>
      <footer>
        <button disabled={all.length === 0} onClick={() => download(exportBackup(all, new Date()))}>
          Export all
        </button>
        <label className="button">
          Import backup
          <input type="file" accept="application/json,.json" onChange={importBackup} />
        </label>
      </footer>
    </aside>
  );
}
