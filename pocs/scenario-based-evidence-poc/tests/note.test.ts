import { describe, expect, test } from "bun:test";
import { applyDraft, inlineImages, insertImages, removeImage, sortNotes } from "../src/features/notes/note.ts";
import { aNote, anImage } from "./builders.ts";

describe("note", () => {
  test("pinned notes stay on top even when another note is newer", () => {
    const sorted = sortNotes([aNote({ id: "old", updatedAt: 1 }), aNote({ id: "new", updatedAt: 3 }), aNote({ id: "pinned", updatedAt: 2, pinned: true })]);
    expect(sorted.map(({ id }) => id)).toEqual(["pinned", "new", "old"]);
  });

  test("saving a draft keeps the pin, so typing never unpins a note", () => {
    expect(applyDraft(aNote({ pinned: true }), { title: "T", body: "B", images: [] }, 9)).toEqual(aNote({ pinned: true, title: "T", body: "B", updatedAt: 9 }));
  });

  test("an image added in the middle of a line goes on its own line so the text around it survives", () => {
    const draft = insertImages(aNote({ body: "beforeafter" }), [anImage()], 6);
    expect(draft.body).toBe("before\n![lake.png](image:i1)\nafter");
  });

  test("brackets in a file name do not break the image reference", () => {
    const draft = insertImages(aNote(), [anImage({ name: "trip [1].png" })], 0);
    expect(inlineImages(draft)).toBe("![trip  1 .png](data:image/png;base64,AAAA)\n");
  });

  test("removing one image keeps the other image and its reference", () => {
    const two = insertImages(aNote(), [anImage(), anImage({ id: "i2", name: "hill.png" })], 0);
    const left = removeImage(two, "i1");
    expect(left.images.map(({ id }) => id)).toEqual(["i2"]);
    expect(left.body.trim()).toBe("![hill.png](image:i2)");
  });
});
