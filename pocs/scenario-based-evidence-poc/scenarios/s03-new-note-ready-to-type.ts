import { expect } from "@playwright/test";
import { button, titleField } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s03NewNoteReadyToType: Scenario = {
  id: "S03",
  title: "A new note is ready for typing",
  steps: "Press `New note` and type `Milk` without clicking anywhere else. The word must land in the title.",
  run: async (page) => {
    await button(page, "New note").click();
    await expect(titleField(page)).toBeVisible();
    await page.keyboard.type("Milk");
    await expect(titleField(page)).toHaveValue("Milk");
  },
};
