import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { type Browser, expect, type Page } from "@playwright/test";
import type { Scenario } from "../scenarios/scenario.ts";

export type Result = { readonly passed: boolean; readonly observed: string };
export type Recording = Result & { readonly screenshot: string; readonly video: string };

const DEFAULT_VIEWPORT = { width: 960, height: 600 };
const PAUSE_MS = 900;
const SHOT_HEIGHT = 360;

const check = expect.configure({ timeout: 3000 });

function dataUrl(type: string, bytes: Buffer): string {
  return `data:${type};base64,${bytes.toString("base64")}`;
}

function clean(message: string): string {
  const plain = message.replace(/\x1b\[[0-9;]*m/g, "");
  const lines = plain.split("\n").filter((line) => /^\s*(Expected|Received)/.test(line));
  return (lines.length > 0 ? lines : plain.split("\n").slice(0, 2)).map((line) => line.trim()).join("\n");
}

async function attempt(scenario: Scenario, page: Page): Promise<Result> {
  try {
    await scenario.run(page);
    return { passed: true, observed: "" };
  } catch (error) {
    return { passed: false, observed: clean(error instanceof Error ? error.message : String(error)) };
  }
}

async function openPage(browser: Browser, scenario: Scenario, url: string, videoDirectory?: string): Promise<Page> {
  const viewport = scenario.viewport ?? DEFAULT_VIEWPORT;
  const context = await browser.newContext({
    baseURL: url,
    viewport,
    ...(scenario.timezoneId && { timezoneId: scenario.timezoneId }),
    ...(scenario.permissions && { permissions: [...scenario.permissions] }),
    ...(videoDirectory && { recordVideo: { dir: videoDirectory, size: viewport } }),
  });
  const page = await context.newPage();
  await page.goto("/");
  await check(page.getByRole("button", { name: "New note" })).toBeVisible();
  return page;
}

export async function runOnce(browser: Browser, scenario: Scenario, url: string): Promise<Result> {
  const page = await openPage(browser, scenario, url);
  try {
    return await attempt(scenario, page);
  } finally {
    await page.context().close();
  }
}

async function screenshotOf(page: Page, selector: string): Promise<string> {
  const box = await page.locator(selector).boundingBox();
  if (!box) throw new Error(`${selector} is not on the screen`);
  return dataUrl("image/png", await page.screenshot({ clip: { ...box, height: Math.min(box.height, SHOT_HEIGHT) } }));
}

export async function record(browser: Browser, scenario: Scenario, url: string): Promise<Recording> {
  const directory = await mkdtemp(join(tmpdir(), "personal-notes-video-"));
  try {
    const page = await openPage(browser, scenario, url, directory);
    await page.waitForTimeout(PAUSE_MS);
    const result = await attempt(scenario, page);
    const screenshot = await screenshotOf(page, scenario.focus ?? "main");
    await page.waitForTimeout(PAUSE_MS);
    const video = page.video();
    await page.context().close();
    if (!video) throw new Error(`no video for ${scenario.id}`);
    return { ...result, screenshot, video: dataUrl("video/webm", await readFile(await video.path())) };
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
}
