import { expect, type BrowserContext, type Page, type WebSocketRoute } from "@playwright/test";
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

type NostrEvent = { readonly kind: number; readonly id: string; readonly tags: readonly (readonly string[])[] };
type Filter = { readonly kinds?: readonly number[]; readonly "#x"?: readonly string[] };

export class FakeRelay {
  private readonly subs = new Map<WebSocketRoute, Map<string, Filter>>();

  async serve(context: BrowserContext): Promise<void> {
    await context.routeWebSocket(/^wss:/, (socket) => {
      const mine = new Map<string, Filter>();
      this.subs.set(socket, mine);
      socket.onMessage((raw) => this.handle(socket, mine, JSON.parse(String(raw))));
      socket.onClose(() => void this.subs.delete(socket));
    });
  }

  private handle(socket: WebSocketRoute, mine: Map<string, Filter>, [type, a, b]: [string, unknown, unknown]): void {
    if (type === "REQ") {
      mine.set(String(a), b as Filter);
      socket.send(JSON.stringify(["EOSE", a]));
    }
    if (type === "CLOSE") mine.delete(String(a));
    if (type !== "EVENT") return;
    const event = a as NostrEvent;
    socket.send(JSON.stringify(["OK", event.id, true, ""]));
    const topics = event.tags.filter((t) => t[0] === "x").map((t) => t[1]);
    for (const [other, subs] of this.subs) {
      if (other.url() !== socket.url()) continue;
      for (const [id, f] of subs) {
        if (f.kinds?.includes(event.kind) && f["#x"]?.some((x) => topics.includes(x))) other.send(JSON.stringify(["EVENT", id, event]));
      }
    }
  }
}
