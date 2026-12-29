import { expect } from "@playwright/test";
import { dropFiles, picture, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s11MixedDrop: Scenario = {
  id: "S11",
  title: "Dropping an image with another file keeps the image",
  steps: "Drop `lake.png` and `plan.pdf` together on a note. The image must be added, and a message must say the PDF was refused.",
  run: async (page) => {
    await writeNote(page, "Trip", "Photos:\n");
    await dropFiles(page, [await picture(page, "lake.png", 200), { name: "plan.pdf", mimeType: "application/pdf", buffer: Buffer.from("%PDF-1.4") }]);
    await expect(page.locator(".toast")).toContainText("plan.pdf is not an image");
    await expect(page.locator(".images li")).toHaveCount(1);
  },
};
