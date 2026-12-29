import { expect } from "@playwright/test";
import { showPreview, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s20LongLinkFits: Scenario = {
  id: "S20",
  title: "A long address does not push the page sideways",
  steps: "Write a 240 character address and open the preview. The page must not scroll sideways.",
  run: async (page) => {
    await writeNote(page, "Long link", `https://maps.app/${"route-to-the-lake-".repeat(13)}`);
    await showPreview(page);
    const overflow = await page.locator("main").evaluate((main) => main.scrollWidth - main.clientWidth);
    expect(overflow, "pixels hidden to the right").toBe(0);
  },
};
