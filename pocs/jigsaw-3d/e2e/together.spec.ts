import { expect, test, type Browser, type Page } from "@playwright/test";
import { dragPiece, FakeRelay, firstUnplaced, openApp, snapshot, waitPhase } from "./helpers";

async function newPlayer(browser: Browser, relay: FakeRelay): Promise<Page> {
  const context = await browser.newContext();
  await relay.serve(context);
  return context.newPage();
}

async function shareAs(page: Page, name: string): Promise<string> {
  await openApp(page);
  await page.getByTestId("share").click();
  await page.getByTestId("name-input").fill(name);
  await page.getByTestId("name-save").click();
  return page.getByTestId("room-link").inputValue();
}

async function joinAs(page: Page, link: string, name: string): Promise<void> {
  await page.goto(link);
  await expect(page.getByTestId("name-dialog")).toContainText("You are invited");
  await expect(page.getByTestId("name-save")).toBeDisabled();
  await page.getByTestId("name-input").fill(name);
  await page.getByTestId("name-save").click();
}

const samePuzzle = async (a: Page, b: Page) => {
  const read = (p: Page) => p.evaluate(() => JSON.stringify(window.jigsawProbe?.().unplaced));
  await expect.poll(async () => (await read(a)) === (await read(b))).toBe(true);
};

test("two people on the same link see each other's names, pieces and new puzzles", async ({ browser }) => {
  const relay = new FakeRelay();
  const ana = await newPlayer(browser, relay);
  const bob = await newPlayer(browser, relay);
  const link = await shareAs(ana, "Ana");
  await dragPiece(ana, await firstUnplaced(ana), "home");
  await joinAs(bob, link, "Bob");
  await expect(ana.getByTestId("players")).toContainText("Bob", { timeout: 30_000 });
  await expect(bob.getByTestId("players")).toContainText("Ana");
  await expect(bob.getByTestId("progress-text")).toContainText("1 of 24");

  await dragPiece(bob, await firstUnplaced(bob), "home");
  await expect(ana.getByTestId("progress-text")).toContainText("2 of 24");
  await samePuzzle(ana, bob);

  await bob.getByTestId("file-input").setInputFiles("public/samples/golden-valley.jpg");
  await expect.poll(async () => (await snapshot(ana)).pictureName, { timeout: 20_000 }).toBe("golden-valley.jpg");
  await waitPhase(ana, "playing");
  await waitPhase(bob, "playing");
  await samePuzzle(ana, bob);

  await ana.getByTestId("auto-solve").click();
  await waitPhase(bob, "solved");
  await waitPhase(ana, "solved");
  await ana.context().close();
  await expect(bob.getByTestId("players")).not.toContainText("Ana", { timeout: 30_000 });
  await bob.context().close();
});

test("a piece held by one player shows that player's color, moves live for the other and cannot be taken", async ({ browser }) => {
  const relay = new FakeRelay();
  const ana = await newPlayer(browser, relay);
  const bob = await newPlayer(browser, relay);
  await joinAs(bob, await shareAs(ana, "Ana"), "Bob");
  await expect(bob.getByTestId("players")).toContainText("Ana", { timeout: 30_000 });
  await waitPhase(bob, "playing");
  await samePuzzle(ana, bob);
  const id = await firstUnplaced(ana);
  const at = (p: Page) => p.evaluate((i) => window.jigsawProbe?.().pieceScreen(i), id);
  const start = await at(ana);
  const seen = await at(bob);
  if (!start || !seen) throw new Error("piece off screen");
  await ana.mouse.move(start.x, start.y);
  await ana.mouse.down();
  for (let i = 1; i <= 12; i++) {
    await ana.mouse.move(start.x + i * 5, start.y - i * 4);
    await ana.waitForTimeout(30);
  }
  await expect.poll(async () => Math.abs(((await at(bob))?.x ?? 0) - seen.x)).toBeGreaterThan(25);
  const color = (p: Page, i: number) => p.evaluate((n) => window.jigsawProbe?.().borderColor(n), i);
  expect(await color(ana, id)).toBe("#ffb000");
  expect(await color(bob, id)).toBe("#ffb000");
  await dragPiece(bob, id, "home");
  expect((await snapshot(bob)).placed).toBe(0);
  const other = await bob.evaluate((n) => window.jigsawProbe?.().unplaced.find((i) => i !== n), id);
  const spot = await bob.evaluate((n) => window.jigsawProbe?.().pieceScreen(n ?? -1), other);
  if (other === undefined || !spot) throw new Error("piece off screen");
  await bob.mouse.move(spot.x, spot.y);
  await bob.mouse.down();
  await expect.poll(() => color(ana, other)).toBe("#2f9bff");
  expect(await color(ana, id)).toBe("#ffb000");
  await bob.mouse.up();
  await ana.mouse.up();
  await expect.poll(() => color(bob, id)).toBeUndefined();
  await expect.poll(() => color(ana, other)).toBeUndefined();
  await ana.context().close();
  await bob.context().close();
});

test("the person who shared can close the tab and come back to the same table", async ({ browser }) => {
  const ana = await newPlayer(browser, new FakeRelay());
  const link = await shareAs(ana, "Ana");
  await dragPiece(ana, await firstUnplaced(ana), "home");
  await ana.goto("about:blank");
  await openApp(ana);
  expect((await snapshot(ana)).placed).toBe(0);
  await ana.getByTestId("saved-table").click();
  await expect(ana.getByTestId("name-dialog")).toBeVisible();
  await expect(ana.getByTestId("name-input")).toHaveValue("Ana");
  await ana.getByTestId("name-save").click();
  await expect(ana.getByTestId("room-link")).toHaveValue(link);
  await expect(ana.getByTestId("progress-text")).toContainText("1 of 24");
  await ana.context().close();
});
