import { expect } from "@playwright/test";
import { bodyOf, titleField, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s01ReloadKeepsNote: Scenario = {
  id: "S01",
  title: "Reload right after typing keeps every word",
  steps: "Press `New note`, type a title and a body, and reload the page at once. Both must still be there.",
  fullSpeed: true,
  run: async (page) => {
    await writeNote(page, "Dentist", "");
    await bodyOf(page).pressSequentially("Tuesday at 9:30, bring the X-ray");
    await page.reload();
    await expect(titleField(page)).toHaveValue("Dentist");
    await expect(bodyOf(page)).toHaveValue("Tuesday at 9:30, bring the X-ray");
  },
};
