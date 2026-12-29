import { chromium } from "@playwright/test";
import { addImages, bodyOf, button, openNote, picture, saved, showPreview, writeNote } from "../scenarios/actions.ts";

const url = process.env.NOTES_URL ?? "http://localhost:5311";
const browser = await chromium.launch({ headless: true });

try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  const shot = async (name: string) => {
    await page.screenshot({ path: `printscreens/${name}.png` });
    process.stdout.write(`printscreen ${name}\n`);
  };
  await page.goto(url);
  await button(page, "New note").waitFor();
  await shot("01-first-visit");
  await writeNote(page, "Bread recipe", "1. Mix flour, water and salt\n2. Wait one hour\n\nServe with **olive oil**.");
  await writeNote(page, "Resumé notes", "Ask Ana to read the résumé before Friday.");
  await writeNote(page, "Lake weekend", "## Pack\n- [x] tent\n- [ ] stove\n  - gas\n  - matches\n\nLeave at **7am**. Route: [map](https://www.openstreetmap.org)\n");
  await addImages(page, [await picture(page, "lake.png", 200), await picture(page, "hills.png", 30)]);
  await page.locator(".images li").nth(1).waitFor();
  await button(page, "Pin").click();
  await button(page, "Unpin").waitFor();
  await saved(page);
  await shot("02-write");
  await showPreview(page);
  await shot("03-preview");
  await page.getByLabel("Search notes").fill("resume");
  await openNote(page, "Resumé notes");
  await shot("04-search");
  await page.getByLabel("Search notes").fill("");
  await button(page, "Delete").click();
  await button(page, "Undo").waitFor();
  await shot("05-delete-and-undo");
  await page.setViewportSize({ width: 390, height: 780 });
  await shot("06-phone-list");
  await openNote(page, "Lake weekend");
  await bodyOf(page).waitFor();
  await shot("07-phone-note");
} finally {
  await browser.close();
}
