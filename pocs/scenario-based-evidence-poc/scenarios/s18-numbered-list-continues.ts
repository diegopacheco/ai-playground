import { expect } from "@playwright/test";
import { previewOf, showPreview, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s18NumberedListContinues: Scenario = {
  id: "S18",
  title: "A numbered list keeps its numbers after a paragraph",
  steps: "Write step 1, a paragraph, then step 2. The preview must number the second step **2**.",
  run: async (page) => {
    await writeNote(page, "Recipe", "1. Mix the flour\n\nWait one hour.\n\n2. Bake it");
    await showPreview(page);
    await expect(previewOf(page).locator("ol").nth(1)).toHaveJSProperty("start", 2);
  },
};
