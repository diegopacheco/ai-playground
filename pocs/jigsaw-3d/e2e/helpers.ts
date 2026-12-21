import { expect, type Page } from "@playwright/test";
import type { Phase } from "../src/game/engine";

export async function waitPhase(page: Page, phase: Phase, timeout = 60_000): Promise<void> {
  await page.waitForFunction((p) => window.jigsawProbe?.().snapshot.phase === p, phase, { timeout });
}

export async function openApp(page: Page): Promise<void> {
  await page.goto("/");
  await waitPhase(page, "playing");
}

export async function snapshot(page: Page) {
  const s = await page.evaluate(() => window.jigsawProbe?.().snapshot);
  if (!s) throw new Error("probe missing");
  return s;
}

export async function dragPiece(page: Page, id: number, to: "home" | { readonly dx: number; readonly dy: number }): Promise<void> {
  const points = await page.evaluate(
    ([pid]) => {
      const p = window.jigsawProbe?.();
      return { from: p?.pieceScreen(pid), home: p?.homeScreen(pid) };
    },
    [id] as const,
  );
  const { from, home } = points;
  if (!from || !home) throw new Error(`piece ${id} not on screen`);
  const target = to === "home" ? home : { x: from.x + to.dx, y: from.y + to.dy };
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  for (let i = 1; i <= 12; i++) await page.mouse.move(from.x + ((target.x - from.x) * i) / 12, from.y + ((target.y - from.y) * i) / 12);
  await page.mouse.up();
  await page.waitForTimeout(400);
}

export async function firstUnplaced(page: Page): Promise<number> {
  const id = await page.evaluate(() => window.jigsawProbe?.().unplaced[0]);
  expect(id).toBeDefined();
  return id ?? -1;
}
