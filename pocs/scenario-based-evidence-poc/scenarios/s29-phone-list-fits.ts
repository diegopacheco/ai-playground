import { expect } from "@playwright/test";
import { button, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s29PhoneListFits: Scenario = {
  id: "S29",
  title: "The phone list fits the screen when notes have long text",
  steps: "On a 390 px wide screen, write a note with a long line and go back to the list. The whole `New note` button must be on the screen.",
  focus: "body",
  viewport: { width: 390, height: 700 },
  run: async (page) => {
    await writeNote(page, "Bread recipe", "Mix flour, water and salt, wait one hour, then bake it until the crust is dark and serve it warm");
    await page.getByRole("link", { name: "All notes" }).click();
    const box = await button(page, "New note").boundingBox();
    expect(box && Math.ceil(box.x + box.width), "right edge of the button").toBeLessThanOrEqual(390);
  },
};
