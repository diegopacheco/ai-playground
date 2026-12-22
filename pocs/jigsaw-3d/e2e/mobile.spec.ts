import { expect, test, type CDPSession, type Page } from "@playwright/test";
import { firstUnplaced, openApp, snapshot, waitPhase } from "./helpers";

test.use({ viewport: { width: 390, height: 780 }, hasTouch: true, isMobile: true, deviceScaleFactor: 3 });

type Dot = { readonly x: number; readonly y: number; readonly id: number };
const touch = (cdp: CDPSession, type: "touchStart" | "touchMove" | "touchEnd", touchPoints: Dot[]) => cdp.send("Input.dispatchTouchEvent", { type, touchPoints });

const screen = (page: Page, id: number) =>
  page.evaluate((i) => {
    const p = window.jigsawProbe?.();
    return { from: p?.pieceScreen(i), home: p?.homeScreen(i) };
  }, id);

test("on a phone every piece is on screen, clear of the buttons, and big enough to touch", async ({ page }) => {
  await openApp(page);
  const dock = await page.getByTestId("dock").boundingBox();
  if (!dock) throw new Error("no dock");
  for (const id of (await page.evaluate(() => window.jigsawProbe?.().unplaced)) ?? []) {
    const { from } = await screen(page, id);
    expect(from?.x).toBeGreaterThan(5);
    expect(from?.x).toBeLessThan(385);
    expect(from?.y).toBeGreaterThan(50);
    expect(from?.y).toBeLessThan(dock.y);
  }
  const a = await screen(page, 0);
  const b = await screen(page, 1);
  expect(Math.abs((a.home?.x ?? 0) - (b.home?.x ?? 0))).toBeGreaterThan(36);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test("a finger drags a piece home", async ({ page }) => {
  await openApp(page);
  const cdp = await page.context().newCDPSession(page);
  const id = await firstUnplaced(page);
  const { from, home } = await screen(page, id);
  if (!from || !home) throw new Error("piece off screen");
  await touch(cdp, "touchStart", [{ ...from, id: 1 }]);
  for (let i = 1; i <= 10; i++) await touch(cdp, "touchMove", [{ x: from.x + ((home.x - from.x) * i) / 10, y: from.y + ((home.y - from.y) * i) / 10, id: 1 }]);
  await touch(cdp, "touchEnd", []);
  await expect(page.getByTestId("progress-text")).toContainText("1 of 24");
});

test("two fingers zoom even when the first one lands on a piece", async ({ page }) => {
  await openApp(page);
  const cdp = await page.context().newCDPSession(page);
  const id = await firstUnplaced(page);
  const gap = async () => {
    const a = await screen(page, 0);
    const b = await screen(page, 1);
    return Math.abs((a.home?.x ?? 0) - (b.home?.x ?? 0));
  };
  const before = await gap();
  const { from } = await screen(page, id);
  if (!from) throw new Error("piece off screen");
  const side = from.x < 195 ? 1 : -1;
  await touch(cdp, "touchStart", [{ ...from, id: 1 }]);
  await touch(cdp, "touchStart", [{ ...from, id: 1 }, { x: from.x + 40 * side, y: from.y, id: 2 }]);
  for (let i = 1; i <= 10; i++) await touch(cdp, "touchMove", [{ ...from, id: 1 }, { x: from.x + (40 + i * 6) * side, y: from.y, id: 2 }]);
  await touch(cdp, "touchEnd", []);
  await expect.poll(gap).toBeGreaterThan(before * 1.3);
  expect((await snapshot(page)).placed).toBe(0);
});

test("the options sheet opens, picks a picture and gets out of the way", async ({ page }) => {
  await openApp(page);
  await expect(page.getByTestId("share")).toBeHidden();
  await page.getByTestId("options").tap();
  await expect(page.getByTestId("share")).toBeVisible();
  await page.getByText("Yosemite").tap();
  await expect(page.getByTestId("share")).toBeHidden();
  await expect.poll(async () => (await snapshot(page)).pictureName).toBe("Yosemite");
  await waitPhase(page, "playing");
});
