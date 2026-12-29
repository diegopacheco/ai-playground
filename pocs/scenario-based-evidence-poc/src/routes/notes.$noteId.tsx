import { createFileRoute, Link } from "@tanstack/react-router";
import { NoteEditor } from "../features/notes/components/note-editor.tsx";
import { useNotes } from "../features/notes/hooks.ts";

export const Route = createFileRoute("/notes/$noteId")({ component: NotePage });

function NotePage() {
  const { noteId } = Route.useParams();
  const { data: notes, isPending } = useNotes();
  const note = notes?.find(({ id }) => id === noteId);
  if (isPending) return <div className="editor skeleton" />;
  if (note) return <NoteEditor key={note.id} note={note} />;
  return (
    <div className="welcome">
      <h1>This note does not exist</h1>
      <p>It was deleted, or it lives in another browser.</p>
      <Link to="/">Back to all notes</Link>
    </div>
  );
}
