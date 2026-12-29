import { expect } from "@playwright/test";
import { bodyOf, saved, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s27TwoTabs: Scenario = {
  id: "S27",
  title: "Two tabs with the same note do not overwrite each other",
  steps: "Open one note in two tabs. Write in the first tab, then add a word in the second. The text of the first tab must survive.",
  run: async (page) => {
    await writeNote(page, "Shared", "start");
    const other = await page.context().newPage();
    await other.goto(page.url());
    await expect(bodyOf(other)).toHaveValue("start");
    await bodyOf(other).fill("start, a long paragraph from the other tab");
    await saved(other);
    await page.bringToFront();
    await bodyOf(page).press("ControlOrMeta+End");
    await page.keyboard.type("!");
    await expect(bodyOf(page)).toHaveValue("start, a long paragraph from the other tab!");
  },
};
