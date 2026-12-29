import { expect } from "@playwright/test";
import { listOf, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s08SearchSymbols: Scenario = {
  id: "S08",
  title: "Search finds text that has Markdown symbols in it",
  steps: "Write a note with `~/.zshrc` and search for `~/.zshrc`. The note must be listed.",
  focus: ".sidebar",
  run: async (page) => {
    await writeNote(page, "Shell setup", "Aliases live in ~/.zshrc on the laptop");
    await page.getByLabel("Search notes").fill("~/.zshrc");
    await expect(listOf(page)).toHaveCount(1);
  },
};
