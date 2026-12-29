import { expect } from "@playwright/test";
import { addImages, downloadFrom, picture, textOf, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s21ExportHtml: Scenario = {
  id: "S21",
  title: "An exported HTML file opens alone with its image",
  steps: "Export a note with an image as HTML and open the file. Title, text and image must be there.",
  run: async (page) => {
    await writeNote(page, "Lake & hills", "**Best** day");
    await addImages(page, [await picture(page, "lake.png", 200)]);
    await expect(page.locator(".images li")).toHaveCount(1);
    const download = await downloadFrom(page, "Export HTML");
    expect(download.suggestedFilename()).toBe("Lake & hills.html");
    await page.setContent(await textOf(download));
    await expect(page.getByRole("heading")).toHaveText("Lake & hills");
    await expect(page.locator("strong")).toHaveText("Best");
    await expect(page.locator("img")).toHaveJSProperty("naturalWidth", 480);
  },
};
