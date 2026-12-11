const { test, expect } = require("@playwright/test");

const url = process.env.PLAYER_URL;

test("film plays muted, seeks, loops and downloads over HTTP", async ({ page }) => {
  const response = await page.goto(url);
  expect(response.status()).toBe(200);
  const video = page.locator("video");
  await expect.poll(() => video.evaluate(v => v.currentTime)).toBeGreaterThan(0.3);
  const state = await video.evaluate(v => [v.videoWidth, v.videoHeight, v.muted, v.controls]);
  expect(state).toEqual([1280, 720, true, true]);
  await video.evaluate(v => { v.currentTime = v.duration - 0.2; });
  await expect.poll(() => video.evaluate(v => v.currentTime)).toBeLessThan(1.5);
  const download = page.waitForEvent("download");
  await page.getByRole("link", { name: "Download WebM" }).click();
  const file = await download;
  expect(file.suggestedFilename()).toBe("porto-alegre.webm");
  expect(await file.failure()).toBeNull();
});

test("reduced motion opens on a still frame and mobile playback works", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto(url);
  const video = page.locator("video");
  expect(await video.evaluate(v => v.paused)).toBe(true);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  await video.evaluate(v => v.play());
  await expect.poll(() => video.evaluate(v => v.currentTime)).toBeGreaterThan(0.2);
});
