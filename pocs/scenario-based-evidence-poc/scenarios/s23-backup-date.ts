import { expect } from "@playwright/test";
import { downloadFrom, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s23BackupDate: Scenario = {
  id: "S23",
  title: "The backup file has the local date",
  steps: "In Los Angeles at 21:30 on December 28, press `Export all`. The file name must say `2026-12-28`.",
  timezoneId: "America/Los_Angeles",
  run: async (page) => {
    await page.clock.setFixedTime(new Date("2026-12-29T05:30:00Z"));
    await writeNote(page, "Late night", "written at 21:30");
    const download = await downloadFrom(page, "Export all");
    expect(download.suggestedFilename()).toBe("personal-notes-2026-12-28.json");
  },
};
