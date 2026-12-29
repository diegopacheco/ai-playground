import { expect } from "@playwright/test";
import { previewOf, showPreview, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s19NestedList: Scenario = {
  id: "S19",
  title: "A list inside a list keeps its levels",
  steps: "Write `- Fruit` with `  - Apple` under it. The preview must show Apple one level deeper.",
  run: async (page) => {
    await writeNote(page, "Shopping", "- Fruit\n  - Apple\n  - Pear\n- Bread");
    await showPreview(page);
    await expect(previewOf(page).locator("ul ul > li")).toHaveText(["Apple", "Pear"]);
  },
};
