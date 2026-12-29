import { expect } from "@playwright/test";
import { writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s09ListSnippet: Scenario = {
  id: "S09",
  title: "The list shows task text without Markdown marks",
  steps: "Write a task list with a done and an open item. The snippet in the list must read `tent stove`.",
  focus: ".sidebar",
  run: async (page) => {
    await writeNote(page, "Packing", "- [x] tent\n- [ ] stove");
    await expect(page.locator(".snippet").first()).toHaveText("tent stove");
  },
};
