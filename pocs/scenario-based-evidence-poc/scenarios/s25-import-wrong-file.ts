import { expect } from "@playwright/test";
import { importBackup, listOf, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s25ImportWrongFile: Scenario = {
  id: "S25",
  title: "A wrong file is refused and the notes stay",
  steps: "Import a file that is not a backup. A message must explain it, and the note must stay.",
  run: async (page) => {
    await writeNote(page, "Safe", "still here");
    await importBackup(page, "not a backup");
    await expect(page.locator(".toast")).toHaveText("This file is not a Personal Notes backup.");
    await expect(listOf(page)).toHaveCount(1);
  },
};
