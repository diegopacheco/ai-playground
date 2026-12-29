import { expect } from "@playwright/test";
import { downloadFrom, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s22ExportLongEmojiTitle: Scenario = {
  id: "S22",
  title: "A long title with emoji gives a clean file name",
  steps: "Name a note with 79 letters and then a boat emoji, and export it. The file name must not have a broken character.",
  run: async (page) => {
    await writeNote(page, `${"b".repeat(79)}🚤🚤`, "sail");
    const download = await downloadFrom(page, "Export Markdown");
    expect(download.suggestedFilename()).toMatch(/^b{79}(🚤)*\.md$/u);
  },
};
