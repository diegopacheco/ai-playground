import { expect } from "@playwright/test";
import { button, listOf, saved, titleField } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s04DoubleClickNewNote: Scenario = {
  id: "S04",
  title: "A double click on New note makes one note",
  steps: "Double click `New note`. The list must have **1 note**.",
  focus: ".sidebar",
  fullSpeed: true,
  run: async (page) => {
    await button(page, "New note").dblclick();
    await expect(titleField(page)).toBeVisible();
    await saved(page);
    await page.waitForTimeout(400);
    await expect(listOf(page)).toHaveCount(1);
  },
};
