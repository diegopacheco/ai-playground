import { describe, expect, test } from "bun:test";
import { findRanges, searchNotes, snippetOf } from "../src/features/notes/search.ts";
import { aNote } from "./builders.ts";

const cut = (text: string, query: string) => findRanges(text, query).map(({ start, end }) => text.slice(start, end));

describe("search", () => {
  test("plain letters find accented words in both unicode forms, so nobody has to type accents", () => {
    expect(cut("São João".normalize("NFC"), "sao")).toEqual(["São".normalize("NFC")]);
    expect(cut("São João".normalize("NFD"), "sao")).toEqual(["São".normalize("NFD")]);
  });

  test("every word must be in the note, in any order", () => {
    const notes = [aNote({ id: "a", title: "Trip", body: "buy tickets" }), aNote({ id: "b", title: "Trip", body: "pack" })];
    expect(searchNotes(notes, "tickets trip").map(({ id }) => id)).toEqual(["a"]);
  });

  test("overlapping words are merged into one highlight", () => {
    expect(cut("notebook", "note tebo")).toEqual(["notebo"]);
  });

  test("a match far into the note is still visible in the snippet", () => {
    expect(snippetOf(`${"word ".repeat(60)}needle`, "needle")).toContain("needle");
  });

  test("symbols that are not Markdown stay searchable, so a path or a formula can be found", () => {
    const notes = [aNote({ id: "path", body: "in ~/.zshrc" }), aNote({ id: "math", body: "2 * 3" }), aNote({ id: "bold", body: "un**believ**able" })];
    expect(searchNotes(notes, "~/.zshrc").map(({ id }) => id)).toEqual(["path"]);
    expect(searchNotes(notes, "2 * 3").map(({ id }) => id)).toEqual(["math"]);
    expect(searchNotes(notes, "unbelievable").map(({ id }) => id)).toEqual(["bold"]);
  });

  test("task marks are not part of the text people read in the list", () => {
    expect(snippetOf("- [x] tent\n- [ ] stove", "")).toBe("tent stove");
  });
});
