import { expect } from "@playwright/test";
import { bodyOf, writeNote } from "./actions.ts";
import type { Scenario } from "./scenario.ts";

export const s14PasteTextWithPicture: Scenario = {
  id: "S14",
  title: "Pasting cells from a spreadsheet keeps the text",
  steps: "Copy content that has both text and a picture, as spreadsheets do, and paste it in a note. The text must be pasted.",
  permissions: ["clipboard-read", "clipboard-write"],
  run: async (page) => {
    await writeNote(page, "Budget", "");
    await page.evaluate(async () => {
      const canvas = document.createElement("canvas");
      canvas.width = 40;
      canvas.height = 40;
      const png = await new Promise<Blob>((resolve, reject) => canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("no blob")))));
      await navigator.clipboard.write([new ClipboardItem({ "text/plain": new Blob(["Rent 1200"], { type: "text/plain" }), "image/png": png })]);
    });
    await bodyOf(page).click();
    await page.keyboard.press("ControlOrMeta+V");
    await expect(bodyOf(page)).toHaveValue("Rent 1200");
  },
};
