import { expect } from "@playwright/test";
import { addImages, button, downloadFrom, importBackup, listOf, openNote, picture, saved, textOf, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s24BackupRoundTrip: Scenario = {
  id: "S24",
  title: "A backup restores a deleted note with its image",
  steps: "Export all, delete the note, import the file. The note must be back with its image.",
  run: async (page) => {
    await writeNote(page, "Keep me", "important");
    await addImages(page, [await picture(page, "proof.png", 280)]);
    await expect(page.locator(".images li")).toHaveCount(1);
    await saved(page);
    const backup = await textOf(await downloadFrom(page, "Export all"));
    await button(page, "Delete").click();
    await expect(listOf(page)).toHaveCount(0);
    await importBackup(page, backup);
    await expect(page.locator(".toast")).toHaveText("Imported 1 note.");
    await openNote(page, "Keep me");
    await expect(page.locator(".images li")).toHaveCount(1);
  },
};
