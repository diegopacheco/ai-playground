import { expect } from "@playwright/test";
import { listOf, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s07SearchAccents: Scenario = {
  id: "S07",
  title: "Search without accents finds and highlights accented words",
  steps: "Search for `resume` with one note written in NFC and one in NFD. Both must be listed with **résumé** highlighted.",
  focus: ".sidebar",
  run: async (page) => {
    await writeNote(page, "My résumé".normalize("NFC"), "first form");
    await writeNote(page, "Old résumé".normalize("NFD"), "second form");
    await page.getByLabel("Search notes").fill("resume");
    await expect(listOf(page)).toHaveCount(2);
    const marks = await page.locator(".note-list mark").allTextContents();
    expect(marks.map((mark) => mark.normalize("NFC"))).toEqual(["résumé", "résumé"]);
  },
};
