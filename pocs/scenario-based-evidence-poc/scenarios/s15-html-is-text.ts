import { expect } from "@playwright/test";
import { previewOf, showPreview, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s15HtmlIsText: Scenario = {
  id: "S15",
  title: "HTML typed in a note never runs",
  steps: "Write `<img src=x onerror=...>` in a note and open the preview. It must show as text.",
  run: async (page) => {
    await writeNote(page, "Snippet", '<img src=x onerror="document.title=1">');
    await showPreview(page);
    await expect(previewOf(page)).toHaveText('<img src=x onerror="document.title=1">');
    await expect(page).toHaveTitle("Personal Notes");
  },
};
