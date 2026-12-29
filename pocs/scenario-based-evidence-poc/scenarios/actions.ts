import { readFile } from "node:fs/promises";
import { type Download, expect, type Page } from "@playwright/test";
import type { Note } from "../src/features/notes/types.ts";

type Upload = { readonly name: string; readonly mimeType: string; readonly buffer: Buffer };

export const bodyOf = (page: Page) => page.getByRole("textbox", { name: "Note", exact: true });
export const titleField = (page: Page) => page.getByLabel("Title");
export const listOf = (page: Page) => page.locator(".note-list .note-item");
export const previewOf = (page: Page) => page.locator(".preview");
export const button = (page: Page, name: string) => page.getByRole("button", { name, exact: true });

export async function saved(page: Page): Promise<void> {
  await expect(page.locator(".status")).toHaveText("Saved", { timeout: 20_000 });
}

export async function writeNote(page: Page, title: string, body: string): Promise<void> {
  const before = page.url();
  await button(page, "New note").click();
  await page.waitForURL((url) => url.href !== before && url.pathname.startsWith("/notes/"));
  await titleField(page).fill(title);
  await bodyOf(page).fill(body);
  await saved(page);
}

export async function openNote(page: Page, title: string): Promise<void> {
  await listOf(page).filter({ hasText: title }).click();
  await expect(titleField(page)).toHaveValue(title);
}

export async function showPreview(page: Page): Promise<void> {
  await button(page, "Preview").click();
  await expect(previewOf(page)).toBeVisible();
}

export async function picture(page: Page, name: string, hue: number): Promise<Upload> {
  const dataUrl = await page.evaluate((h) => {
    const canvas = document.createElement("canvas");
    canvas.width = 480;
    canvas.height = 300;
    const pen = canvas.getContext("2d");
    if (!pen) throw new Error("canvas is not available");
    const sky = pen.createLinearGradient(0, 0, 0, 300);
    sky.addColorStop(0, `hsl(${h} 70% 45%)`);
    sky.addColorStop(1, `hsl(${h + 40} 80% 80%)`);
    pen.fillStyle = sky;
    pen.fillRect(0, 0, 480, 300);
    pen.fillStyle = `hsl(${h} 45% 25%)`;
    pen.beginPath();
    for (const [x, y] of [[0, 300], [0, 220], [110, 120], [210, 230], [320, 90], [480, 240], [480, 300]] as const) pen.lineTo(x, y);
    pen.fill();
    return canvas.toDataURL("image/png");
  }, hue);
  return { name, mimeType: "image/png", buffer: Buffer.from(dataUrl.split(",")[1] ?? "", "base64") };
}

export async function addImages(page: Page, files: readonly Upload[]): Promise<void> {
  await page.locator(".toolbar input[type=file]").setInputFiles([...files]);
}

export async function dropFiles(page: Page, files: readonly Upload[]): Promise<void> {
  const parts = files.map(({ name, mimeType, buffer }) => ({ name, mimeType, base64: buffer.toString("base64") }));
  const transfer = await page.evaluateHandle((items) => {
    const data = new DataTransfer();
    for (const { name, mimeType, base64 } of items) {
      data.items.add(new File([Uint8Array.from(atob(base64), (char) => char.charCodeAt(0))], name, { type: mimeType }));
    }
    return data;
  }, parts);
  await bodyOf(page).dispatchEvent("drop", { dataTransfer: transfer });
}

export async function downloadFrom(page: Page, name: string): Promise<Download> {
  const [download] = await Promise.all([page.waitForEvent("download"), button(page, name).click()]);
  return download;
}

export async function textOf(download: Download): Promise<string> {
  return readFile(await download.path(), "utf8");
}

export async function importBackup(page: Page, content: string): Promise<void> {
  await page.locator(".sidebar input[type=file]").setInputFiles({ name: "backup.json", mimeType: "application/json", buffer: Buffer.from(content) });
}

export function backupOf(notes: readonly Note[]): string {
  return JSON.stringify({ format: "personal-notes-backup", version: 1, notes });
}

export function backupNotes(content: string): Note[] {
  const backup: { notes: Note[] } = JSON.parse(content);
  return backup.notes;
}
