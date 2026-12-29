import { expect } from "@playwright/test";
import { addImages, button, picture, previewOf, showPreview, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s12RemoveOneOfTwo: Scenario = {
  id: "S12",
  title: "Removing one copy of an image keeps the other",
  steps: "Add `hill.png` twice and remove the first. One image must stay in the strip and in the preview.",
  run: async (page) => {
    await writeNote(page, "Hills", "");
    const hill = await picture(page, "hill.png", 30);
    await addImages(page, [hill]);
    await expect(page.locator(".images li")).toHaveCount(1);
    await addImages(page, [hill]);
    await expect(page.locator(".images li")).toHaveCount(2);
    await button(page, "Remove hill.png").first().click();
    await expect(page.locator(".images li")).toHaveCount(1);
    await showPreview(page);
    await expect(previewOf(page).locator("img")).toHaveCount(1);
  },
};
