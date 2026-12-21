import { expect, test } from "@playwright/test";
import { dragPiece, firstUnplaced, openApp, snapshot, waitPhase } from "./helpers";

test("opens on a 24 piece puzzle with an empty progress bar", async ({ page }) => {
  await openApp(page);
  const s = await snapshot(page);
  expect(s.total).toBe(24);
  expect(s.placed).toBe(0);
  await expect(page.getByTestId("progress-text")).toContainText("0 of 24 pieces in place");
  await expect(page.getByTestId("progress-bar")).toHaveAttribute("aria-valuenow", "0");
});

test("dropping a piece on its spot snaps it and moves the progress bar", async ({ page }) => {
  await openApp(page);
  const id = await firstUnplaced(page);
  await dragPiece(page, id, "home");
  await expect(page.getByTestId("progress-text")).toContainText("1 of 24 pieces in place");
  await expect(page.getByTestId("progress-bar")).toHaveAttribute("aria-valuenow", "1");
  const s = await snapshot(page);
  expect(s.byHand).toBe(1);
});

test("dropping a piece in the wrong place does not count", async ({ page }) => {
  await openApp(page);
  const id = await firstUnplaced(page);
  await dragPiece(page, id, { dx: 40, dy: 30 });
  expect((await snapshot(page)).placed).toBe(0);
});

test("every piece count can be chosen and the grid stays close to it", async ({ page }) => {
  await openApp(page);
  for (const n of [8, 52, 100, 1000]) {
    await page.getByTestId(`count-${n}`).click();
    await waitPhase(page, "playing");
    const s = await snapshot(page);
    expect(Math.abs(s.total - n) / n).toBeLessThanOrEqual(0.125);
    await expect(page.getByTestId("progress-text")).toContainText(`of ${s.total.toLocaleString("en-US")} pieces`);
  }
});

test("auto solve places every piece, counts each one and shows the finale", async ({ page }) => {
  await openApp(page);
  await page.getByTestId("count-8").click();
  await waitPhase(page, "playing");
  const id = await firstUnplaced(page);
  await dragPiece(page, id, "home");
  await page.getByTestId("auto-solve").click();
  await expect(page.getByTestId("auto-solve")).toHaveText("Solving…");
  await waitPhase(page, "solved");
  const s = await snapshot(page);
  expect(s.placed).toBe(s.total);
  expect(s.byHand).toBe(1);
  await expect(page.getByTestId("finale")).toContainText("Every piece is home.");
  await expect(page.getByTestId("progress-percent")).toHaveText("100%");
});

test("fourfold turns: a turned piece rotates a quarter on click and snaps once upright on its spot", async ({ page }) => {
  await openApp(page);
  await page.getByTestId("toggle-fourfold").click();
  await waitPhase(page, "playing");
  expect((await snapshot(page)).rotation).toBe(true);
  const turned = await page.evaluate(() => {
    const p = window.jigsawProbe?.();
    return p?.unplaced.find((id) => p.turns(id) !== 0);
  });
  if (turned === undefined) throw new Error("no turned piece");
  const before = await page.evaluate((id) => window.jigsawProbe?.().turns(id), turned);
  await dragPiece(page, turned, "home");
  expect((await snapshot(page)).placed).toBe(0);
  const at = await page.evaluate((id) => window.jigsawProbe?.().pieceScreen(id), turned);
  if (!at) throw new Error("piece off screen");
  await page.mouse.click(at.x, at.y);
  await page.waitForTimeout(400);
  const after = await page.evaluate((id) => window.jigsawProbe?.().turns(id), turned);
  expect(after).toBe(((before ?? 0) + 1) % 4);
  let turns = after ?? 0;
  while (turns !== 0) {
    const p = await page.evaluate((id) => window.jigsawProbe?.().pieceScreen(id), turned);
    if (!p) throw new Error("piece off screen");
    await page.mouse.click(p.x, p.y);
    await page.waitForTimeout(350);
    turns = (await page.evaluate((id) => window.jigsawProbe?.().turns(id), turned)) ?? 0;
  }
  await page.waitForTimeout(300);
  expect((await snapshot(page)).placed).toBe(1);
});

test("uploading a picture cuts a new puzzle from it", async ({ page }) => {
  await openApp(page);
  await page.getByTestId("file-input").setInputFiles("public/samples/golden-valley.jpg");
  await page.waitForFunction(() => window.jigsawProbe?.().snapshot.pictureName === "golden-valley.jpg");
  await waitPhase(page, "playing");
  expect((await snapshot(page)).placed).toBe(0);
});

test("uploading something that is not a picture shows a clear error", async ({ page }) => {
  await openApp(page);
  await page.getByTestId("file-input").setInputFiles({ name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("hello") });
  await expect(page.getByRole("alert")).toContainText("notes.txt is not a picture");
});
