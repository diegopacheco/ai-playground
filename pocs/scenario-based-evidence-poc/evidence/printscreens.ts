import { readdir } from "node:fs/promises";
import { join } from "node:path";
import { chromium } from "@playwright/test";

const ROOT = join(import.meta.dir, "..");
const latest = (await readdir(join(ROOT, "evidences"))).sort().at(-1);
if (!latest) throw new Error("no evidence report, run ./scripts/evidence.sh first");

const browser = await chromium.launch({ headless: true });

try {
  const page = await browser.newPage({ viewport: { width: 1400, height: 800 } });
  const shot = async (name: string) => {
    await page.screenshot({ path: join(ROOT, "printscreens", `${name}.png`) });
    process.stdout.write(`printscreen ${name}\n`);
  };
  const open = (id: string) => page.locator(`[data-open="${id}"]`).last().click();

  await page.goto(`file://${join(ROOT, "evidences", latest, "index.html")}`);
  await shot("08-evidence-report");
  await page.locator("#s08").evaluate((bug) => bug.scrollIntoView());
  await shot("09-evidence-bug");
  await open("s08-after");
  await page.locator("#s08-after video").evaluate(async (video: HTMLVideoElement) => {
    if (!video.ended) await new Promise((resolve) => video.addEventListener("ended", resolve, { once: true }));
  });
  await shot("10-evidence-recording");
  await page.keyboard.press("Escape");
  await open("s08-patch");
  await shot("11-evidence-fix-diff");
  await page.keyboard.press("Escape");
  await page.locator("#scenarios").evaluate((table) => table.scrollIntoView());
  await shot("12-evidence-scenarios");
} finally {
  await browser.close();
}
