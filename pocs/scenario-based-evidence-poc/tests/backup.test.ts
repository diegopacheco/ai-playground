import { describe, expect, test } from "bun:test";
import { BackupError, exportBackup, notesToImport, parseBackup } from "../src/features/notes/backup.ts";
import { exportHtml, exportMarkdown, fileName } from "../src/features/notes/exporting.ts";
import { aNote, anImage } from "./builders.ts";

describe("export and import", () => {
  test("a backup brings back every note with its images", () => {
    const notes = [aNote({ images: [anImage()], body: "![lake](image:i1)", pinned: true })];
    expect(parseBackup(exportBackup(notes, new Date(0)).content)).toEqual(notes);
  });

  test("a file that is not a backup is refused before anything is written", () => {
    expect(() => parseBackup("hello")).toThrow(BackupError);
    expect(() => parseBackup('{"notes":[]}')).toThrow(BackupError);
  });

  test("an old backup never replaces a newer note", () => {
    const current = [aNote({ id: "a", updatedAt: 5 })];
    const imported = [aNote({ id: "a", updatedAt: 4 }), aNote({ id: "b", updatedAt: 1 })];
    expect(notesToImport(current, imported).map(({ id }) => id)).toEqual(["b"]);
  });

  test("a title with slashes becomes one file name", () => {
    expect(fileName("a/b: c?", "md")).toBe("a-b- c.md");
    expect(fileName("///", "md")).toBe("note.md");
  });

  test("exports carry the image data so the file works alone", () => {
    const note = aNote({ images: [anImage()], body: "![lake](image:i1)" });
    expect(exportMarkdown(note).content).toBe("# Groceries\n\n![lake](data:image/png;base64,AAAA)\n");
    expect(exportHtml(note).content).toContain('<img src="data:image/png;base64,AAAA" alt="lake">');
  });

  test("a long title is cut between characters, never inside an emoji", () => {
    expect(fileName(`${"b".repeat(79)}🚤🚤`, "md")).toBe(`${"b".repeat(79)}🚤.md`);
  });

  test("the backup is named after the local day, also late in the evening", () => {
    expect(exportBackup([], new Date(2026, 0, 5, 23, 59)).name).toBe("personal-notes-2026-01-05.json");
  });
});
