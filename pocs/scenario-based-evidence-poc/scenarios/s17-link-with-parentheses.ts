import { expect } from "@playwright/test";
import { previewOf, showPreview, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s17LinkWithParentheses: Scenario = {
  id: "S17",
  title: "A link with parentheses keeps its whole address",
  steps: "Write a link to `https://en.wikipedia.org/wiki/Rust_(fungus)` and open the preview. The link must have the closing parenthesis inside the address.",
  run: async (page) => {
    await writeNote(page, "Reading", "Read [about rust](https://en.wikipedia.org/wiki/Rust_(fungus)) today");
    await showPreview(page);
    await expect(previewOf(page)).toHaveText("Read about rust today");
    await expect(previewOf(page).getByRole("link")).toHaveAttribute("href", "https://en.wikipedia.org/wiki/Rust_(fungus)");
  },
};
