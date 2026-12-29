import { expect } from "@playwright/test";
import { listOf, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s05NewNoteWhileSearching: Scenario = {
  id: "S05",
  title: "A new note shows in the list while a search is active",
  steps: "Search for `bread`, then press `New note` and type a title. The new note must be in the list.",
  focus: ".sidebar",
  run: async (page) => {
    await writeNote(page, "Bread recipe", "flour and water");
    await page.getByLabel("Search notes").fill("bread");
    await expect(listOf(page)).toHaveCount(1);
    await writeNote(page, "Call the plumber", "");
    await expect(listOf(page).filter({ hasText: "Call the plumber" })).toBeVisible();
  },
};
