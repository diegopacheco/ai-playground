import { expect } from "@playwright/test";
import { bodyOf, openNote, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s02SwitchNotes: Scenario = {
  id: "S02",
  title: "Switching notes while typing loses nothing",
  steps: "Type in one note, click another note in the list at once, then come back. The last words must be there.",
  run: async (page) => {
    await writeNote(page, "First", "one");
    await writeNote(page, "Second", "two");
    await bodyOf(page).fill("two, and the end of the thought");
    await openNote(page, "First");
    await expect(bodyOf(page)).toHaveValue("one");
    await openNote(page, "Second");
    await expect(bodyOf(page)).toHaveValue("two, and the end of the thought");
  },
};
