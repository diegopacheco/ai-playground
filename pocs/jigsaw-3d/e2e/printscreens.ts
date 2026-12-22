import { chromium, type Page } from "@playwright/test";
import { dragPiece, FakeRelay, waitPhase } from "./helpers";

const base = process.env.JIGSAW_URL ?? "http://localhost:5293";
const dir = process.argv[2] ?? "printscreens";

async function shot(page: Page, name: string): Promise<void> {
  await page.screenshot({ path: `${dir}/${name}.png` });
  process.stdout.write(`printscreen ${name}\n`);
}

async function placeSome(page: Page, count: number): Promise<void> {
  for (let i = 0; i < count; i++) {
    const id = await page.evaluate(() => {
      const p = window.jigsawProbe?.();
      return p?.unplaced.slice().sort((a, b) => a - b)[0];
    });
    if (id === undefined) return;
    await dragPiece(page, id, "home");
  }
}

const browser = await chromium.launch({ channel: "chrome", headless: true, args: ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"] });
const page = await browser.newPage({ viewport: { width: 1600, height: 1000 }, deviceScaleFactor: 1 });
await page.goto(base);
await waitPhase(page, "playing");
await page.waitForTimeout(1800);
await shot(page, "01-table");

await placeSome(page, 7);
const id = await page.evaluate(() => window.jigsawProbe?.().unplaced[3]);
const from = id === undefined ? undefined : await page.evaluate((pid) => window.jigsawProbe?.().pieceScreen(pid), id);
if (from) {
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move(from.x + 60, from.y - 40, { steps: 8 });
  await page.mouse.move(820, 470, { steps: 12 });
  await page.waitForTimeout(250);
  await shot(page, "02-drag-and-snap");
  await page.mouse.up();
}

await page.getByText("Golden valley").click();
await waitPhase(page, "playing");
await page.getByTestId("count-52").click();
await waitPhase(page, "playing");
await page.getByTestId("toggle-fourfold").click();
await waitPhase(page, "playing");
await page.waitForTimeout(1200);
await shot(page, "03-fourfold-turns");

await page.getByTestId("toggle-fourfold").click();
await waitPhase(page, "playing");
await page.getByTestId("count-100").click();
await waitPhase(page, "playing");
await placeSome(page, 14);
await page.mouse.move(800, 480);
for (let i = 0; i < 9; i++) {
  await page.mouse.wheel(0, -240);
  await page.waitForTimeout(40);
}
await page.mouse.move(800, 300);
await page.mouse.down({ button: "right" });
await page.mouse.move(640, 250, { steps: 12 });
await page.mouse.up({ button: "right" });
await page.waitForTimeout(1500);
await shot(page, "04-close-up-3d");

await page.getByText("Sunset lake").click();
await waitPhase(page, "playing");
await page.getByTestId("count-1000").click();
await waitPhase(page, "playing");
await page.waitForTimeout(1500);
await shot(page, "05-thousand-pieces");

await page.getByTestId("auto-solve").click();
await page.waitForFunction(() => (window.jigsawProbe?.().snapshot.placed ?? 0) > 430, null, { timeout: 30000 });
await shot(page, "06-auto-solve");
await waitPhase(page, "solved");
await page.waitForTimeout(2600);
await shot(page, "07-solved");

const relay = new FakeRelay();
const host = await browser.newContext({ viewport: { width: 1600, height: 1000 } });
const guest = await browser.newContext({ viewport: { width: 390, height: 780 }, hasTouch: true, isMobile: true, deviceScaleFactor: 2 });
await relay.serve(host);
await relay.serve(guest);
const ana = await host.newPage();
await ana.goto(base);
await waitPhase(ana, "playing");
await ana.getByText("Golden Gate Bridge").click();
await waitPhase(ana, "playing");
await ana.getByTestId("share").click();
await ana.getByTestId("name-input").fill("Ana");
await ana.getByTestId("name-save").click();
const bob = await guest.newPage();
await bob.goto(await ana.getByTestId("room-link").inputValue());
await waitPhase(bob, "playing");
await bob.getByTestId("name-input").fill("Bob");
await shot(bob, "09-phone-invite");
await bob.getByTestId("name-save").click();
await ana.getByTestId("players").getByText("Bob").waitFor();
await bob.waitForFunction(() => window.jigsawProbe?.().snapshot.pictureName === "Golden Gate Bridge");
await waitPhase(bob, "playing");
await placeSome(ana, 5);
await ana.getByTestId("leave").scrollIntoViewIfNeeded();
const hold = async (page: Page, index: number, x: number, y: number) => {
  const at = await page.evaluate((i) => {
    const p = window.jigsawProbe?.();
    return p?.pieceScreen(p.unplaced[i] ?? -1);
  }, index);
  if (!at) throw new Error("piece off screen");
  await page.mouse.move(at.x, at.y);
  await page.mouse.down();
  await page.mouse.move(x, y, { steps: 12 });
};
await hold(ana, 2, 700, 520);
await hold(bob, 9, 230, 380);
await ana.waitForTimeout(1500);
await shot(ana, "08-together");
await shot(bob, "10-phone-together");
await ana.mouse.up();
await bob.mouse.up();
await bob.getByTestId("options").tap();
await bob.getByTestId("camera").tap();
await bob.getByTestId("camera-take").waitFor();
await bob.waitForTimeout(600);
await shot(bob, "11-phone-camera");

await browser.close();
