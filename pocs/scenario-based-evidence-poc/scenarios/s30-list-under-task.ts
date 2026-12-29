import { expect } from "@playwright/test";
import { previewOf, showPreview, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s30ListUnderTask: Scenario = {
  id: "S30",
  title: "A list under a task is indented",
  steps: "Write a task `stove` with `gas` under it. In the preview, gas must start further right than the checkbox text.",
  run: async (page) => {
    await writeNote(page, "Packing", "- [ ] stove\n  - gas");
    await showPreview(page);
    const box = await previewOf(page).getByRole("checkbox").boundingBox();
    const nested = await previewOf(page).locator("li li").boundingBox();
    if (!box || !nested) throw new Error("the list is not on the screen");
    expect(nested.x - (box.x + box.width), "pixels between the checkbox and the nested item").toBeGreaterThan(10);
  },
};
