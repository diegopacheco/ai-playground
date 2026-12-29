import { expect } from "@playwright/test";
import { backupNotes, backupOf, bodyOf, downloadFrom, importBackup, textOf, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s26ImportUpdatesOpenNote: Scenario = {
  id: "S26",
  title: "Importing a newer copy of the open note updates the editor",
  steps: "Keep a note open and import a backup with a newer copy of it. The editor must show the imported text.",
  run: async (page) => {
    await writeNote(page, "Plan", "old plan");
    const [note] = backupNotes(await textOf(await downloadFrom(page, "Export all")));
    if (!note) throw new Error("the backup is empty");
    await importBackup(page, backupOf([{ ...note, body: "new plan from the laptop", updatedAt: note.updatedAt + 60_000 }]));
    await expect(page.locator(".toast")).toHaveText("Imported 1 note.");
    await expect(page.locator(".snippet")).toHaveText("new plan from the laptop");
    await expect(bodyOf(page)).toHaveValue("new plan from the laptop");
  },
};
