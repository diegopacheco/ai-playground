import { expect } from "@playwright/test";
import { addImages, button, listOf, openNote, picture, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s06DeleteAndUndo: Scenario = {
  id: "S06",
  title: "Undo brings back the note with its pin and image",
  steps: "Pin a note that has an image, press `Delete`, then `Undo`. The note must return with the pin and the image.",
  run: async (page) => {
    await writeNote(page, "Lake trip", "Bring the tent");
    await addImages(page, [await picture(page, "lake.png", 200)]);
    await button(page, "Pin").click();
    await expect(button(page, "Unpin")).toBeVisible();
    await button(page, "Delete").click();
    await expect(listOf(page)).toHaveCount(0);
    await button(page, "Undo").click();
    await openNote(page, "Lake trip");
    await expect(button(page, "Unpin")).toBeVisible();
    await expect(page.locator(".images li")).toHaveCount(1);
  },
};
