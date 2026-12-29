import { expect } from "@playwright/test";
import { bodyOf, openNote, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s28Phone: Scenario = {
  id: "S28",
  title: "On a phone the list and the note take turns",
  steps: "On a 390 px wide screen, create a note, go back to the list and open it again. Nothing may scroll sideways.",
  viewport: { width: 390, height: 700 },
  run: async (page) => {
    await writeNote(page, "Pocket", "short text");
    await expect(page.locator(".sidebar")).toBeHidden();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
    await page.getByRole("link", { name: "All notes" }).click();
    await expect(page.locator(".sidebar")).toBeVisible();
    await openNote(page, "Pocket");
    await expect(bodyOf(page)).toHaveValue("short text");
  },
};
