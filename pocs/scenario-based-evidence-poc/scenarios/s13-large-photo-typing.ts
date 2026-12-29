import { expect } from "@playwright/test";
import { addImages, bodyOf, saved, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s13LargePhotoTyping: Scenario = {
  id: "S13",
  title: "Typing next to a large photo keeps every word after a reload",
  steps: "Add a photo of about 8 MB, type a sentence, wait 1 second and reload. The whole sentence must be there.",
  run: async (page) => {
    await writeNote(page, "Big photo", "");
    const dataUrl = await page.evaluate(() => {
      const canvas = document.createElement("canvas");
      canvas.width = 1650;
      canvas.height = 1650;
      const pen = canvas.getContext("2d");
      if (!pen) throw new Error("canvas is not available");
      const pixels = pen.createImageData(1650, 1650);
      for (let i = 0; i < pixels.data.length; i++) pixels.data[i] = i % 4 === 3 ? 255 : Math.random() * 256;
      pen.putImageData(pixels, 0, 0);
      return canvas.toDataURL("image/png");
    });
    await addImages(page, [{ name: "large.png", mimeType: "image/png", buffer: Buffer.from(dataUrl.split(",")[1] ?? "", "base64") }]);
    await expect(page.locator(".images li")).toHaveCount(1);
    await saved(page);
    await bodyOf(page).press("ControlOrMeta+End");
    await page.keyboard.type("Taken from the top of the hill at sunset with the old camera", { delay: 25 });
    await page.waitForTimeout(1000);
    await page.reload();
    await expect(bodyOf(page)).toHaveValue(/Taken from the top of the hill at sunset with the old camera$/);
  },
};
