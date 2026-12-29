import { expect } from "@playwright/test";
import { addImages, bodyOf, picture, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s10ImageGoesToEnd: Scenario = {
  id: "S10",
  title: "An image added to a reopened note goes after the text",
  steps: "Reload a note that has text, press `Add images` without clicking in the text. The image must land after the text.",
  run: async (page) => {
    await writeNote(page, "Garden", "Tomatoes are ready.");
    await page.reload();
    await expect(bodyOf(page)).toHaveValue("Tomatoes are ready.");
    await addImages(page, [await picture(page, "garden.png", 110)]);
    await expect(page.locator(".images li")).toHaveCount(1);
    await expect(bodyOf(page)).toHaveValue(/^Tomatoes are ready\.\n!\[garden\.png\]/);
  },
};
