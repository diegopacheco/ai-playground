import { useForm } from "@tanstack/react-form";
import { Link, useNavigate } from "@tanstack/react-router";
import { type ChangeEvent, type ClipboardEvent, type DragEvent, useEffect, useRef, useState } from "react";
import { useToast } from "../../../components/toast.tsx";
import { type ExportFile, exportHtml, exportMarkdown } from "../exporting.ts";
import { download, readImage } from "../files.ts";
import { useDeleteNote, useRestoreNote, useSaveDraft, useSetPinned } from "../hooks.ts";
import { renderMarkdown } from "../markdown.ts";
import { insertImages, removeImage, titleOf } from "../note.ts";
import type { Note, NoteDraft, NoteImage } from "../types.ts";

type NoteEditorProps = { readonly note: Note };

function draftOf({ title, body, images }: Note): NoteDraft {
  return { title, body, images };
}

function ImageStrip({ images, onRemove }: { readonly images: readonly NoteImage[]; readonly onRemove: (id: string) => void }) {
  return (
    <ul className="images" aria-label="Images">
      {images.map((image) => (
        <li key={image.id}>
          <img src={image.dataUrl} alt={image.name} />
          <span title={image.name}>{image.name}</span>
          <button aria-label={`Remove ${image.name}`} onClick={() => onRemove(image.id)}>
            Remove
          </button>
        </li>
      ))}
    </ul>
  );
}

export function NoteEditor({ note }: NoteEditorProps) {
  const [initial] = useState(() => draftOf(note));
  const isEmpty = !initial.title && !initial.body && initial.images.length === 0;
  const [preview, setPreview] = useState(false);
  const caretRef = useRef<number>(undefined);
  const form = useForm({ defaultValues: initial });
  const save = useSaveDraft(note.id);
  const pin = useSetPinned(note.id);
  const remove = useDeleteNote();
  const restore = useRestoreNote();
  const navigate = useNavigate();
  const toast = useToast();

  const lastKnownRef = useRef(note.updatedAt);
  useEffect(() => {
    if (note.updatedAt <= lastKnownRef.current) return;
    lastKnownRef.current = note.updatedAt;
    form.reset(draftOf(note), { keepDefaultValues: true });
  }, [note, form]);

  const update = (draft: NoteDraft) => {
    const now = Math.max(Date.now(), lastKnownRef.current);
    lastKnownRef.current = now;
    form.setFieldValue("title", draft.title);
    form.setFieldValue("body", draft.body);
    form.setFieldValue("images", draft.images);
    save.mutate({ draft, now });
  };

  const addImages = async (files: readonly File[]) => {
    if (files.length === 0) return;
    const at = caretRef.current ?? form.state.values.body.length;
    const results = await Promise.allSettled(files.map(readImage));
    const images = results.flatMap((result) => (result.status === "fulfilled" ? [result.value] : []));
    const problems = results.flatMap((result) => (result.status === "rejected" ? [String(result.reason?.message ?? result.reason)] : []));
    if (images.length > 0) update(insertImages(form.state.values, images, at));
    if (problems.length > 0) toast({ message: problems.join(" "), tone: "error" });
  };

  const pickImages = async (event: ChangeEvent<HTMLInputElement>) => {
    const input = event.currentTarget;
    await addImages([...(input.files ?? [])]);
    input.value = "";
  };

  const pasteImages = (event: ClipboardEvent) => {
    const files = [...event.clipboardData.files];
    if (files.length === 0 || event.clipboardData.types.includes("text/plain")) return;
    event.preventDefault();
    void addImages(files);
  };

  const dropImages = (event: DragEvent) => {
    const files = [...event.dataTransfer.files];
    if (files.length === 0) return;
    event.preventDefault();
    void addImages(files);
  };

  const exportAs = (exporter: (note: Note) => ExportFile) => download(exporter({ ...note, ...form.state.values }));

  const deleteNote = async () => {
    const deleted = { ...note, ...form.state.values };
    await remove.mutateAsync(note.id);
    toast({ message: `Deleted "${titleOf(deleted)}".`, action: { label: "Undo", run: () => restore.mutate(deleted) } });
    await navigate({ to: "/" });
  };

  const status = save.isError ? "Not saved" : save.isPending ? "Saving" : "Saved";

  return (
    <article className="editor" onDrop={dropImages} onDragOver={(event) => event.preventDefault()}>
      <div className="toolbar">
        <Link to="/" className="back">
          All notes
        </Link>
        <div className="modes" role="group" aria-label="View">
          <button aria-pressed={!preview} onClick={() => setPreview(false)}>
            Write
          </button>
          <button aria-pressed={preview} onClick={() => setPreview(true)}>
            Preview
          </button>
        </div>
        <label className="button">
          Add images
          <input type="file" accept="image/*" multiple onChange={pickImages} />
        </label>
        <button aria-pressed={note.pinned} onClick={() => pin.mutate(!note.pinned)}>
          {note.pinned ? "Unpin" : "Pin"}
        </button>
        <button onClick={() => exportAs(exportMarkdown)}>Export Markdown</button>
        <button onClick={() => exportAs(exportHtml)}>Export HTML</button>
        <button className="danger" onClick={deleteNote}>
          Delete
        </button>
        <span className={save.isError ? "status status-error" : "status"}>{status}</span>
      </div>
      <form.Subscribe selector={(state) => state.values}>
        {(draft) => (
          <>
            <input autoFocus={isEmpty} className="title" aria-label="Title" placeholder="Untitled note" value={draft.title} onChange={(event) => update({ ...draft, title: event.target.value })} />
            {preview ? (
              <div className="preview" dangerouslySetInnerHTML={{ __html: renderMarkdown(draft.body, draft.images) || "<p>Nothing to preview yet.</p>" }} />
            ) : (
              <textarea
                className="body"
                aria-label="Note"
                placeholder="Write in Markdown. Paste or drop images here."
                value={draft.body}
                onPaste={pasteImages}
                onSelect={(event) => {
                  caretRef.current = event.currentTarget.selectionStart;
                }}
                onChange={(event) => update({ ...draft, body: event.target.value })}
              />
            )}
            {draft.images.length > 0 && <ImageStrip images={draft.images} onRemove={(id) => update(removeImage(draft, id))} />}
          </>
        )}
      </form.Subscribe>
    </article>
  );
}
