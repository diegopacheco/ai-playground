import { expect } from "@playwright/test";
import { previewOf, showPreview, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s16MathInPreview: Scenario = {
  id: "S16",
  title: "Math with asterisks stays as typed in the preview",
  steps: "Write `2 * 3 * 4 = 24` and open the preview. Both asterisks must be shown.",
  run: async (page) => {
    await writeNote(page, "Math", "2 * 3 * 4 = 24");
    await showPreview(page);
    await expect(previewOf(page)).toHaveText("2 * 3 * 4 = 24");
  },
};
