import { test, expect } from '@playwright/test';
import { pathToFileURL } from 'node:url';
import path from 'node:path';
import fs from 'node:fs/promises';
const url = pathToFileURL(path.resolve('index.html')).href;
test.beforeEach(async ({ page }) => { await page.goto(url); });

test('opens fully offline with no script errors or external requests', async ({ page }) => {
  const errors = [], external = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('request', request => { if (request.url().startsWith('http')) external.push(request.url()); });
  await page.reload();
  await expect(page.locator('#scene-title')).toHaveText('Rio de Janeiro');
  await expect(page.locator('.landmark')).toHaveCount(3);
  const pixels = await page.locator('#diorama').evaluate(canvas => {
    const data = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
    return Array.from(data).filter((value, i) => i % 4 === 3 && value > 0).length;
  });
  expect(pixels).toBeGreaterThan(100000);
  expect(errors).toEqual([]); expect(external).toEqual([]);
});
test('each destination changes the artwork and landmark stories', async ({ page }) => {
  const images = new Set();
  for (const [id, title] of [['rio', 'Rio de Janeiro'], ['amazon', 'Amazônia'], ['salvador', 'Salvador']]) {
    await page.locator(`[data-scene="${id}"]`).click();
    await expect(page.locator('#scene-title')).toHaveText(title);
    await expect(page.locator(`[data-scene="${id}"]`)).toHaveAttribute('aria-pressed', 'true');
    images.add(await page.locator('#diorama').evaluate(canvas => canvas.toDataURL()));
    await page.locator('.landmark').first().click();
    await expect(page.locator('#info-dialog')).toBeVisible();
    await expect(page.locator('#dialog-description')).not.toBeEmpty();
    await page.keyboard.press('Escape');
  }
  expect(images.size).toBe(3);
});
test('lighting changes the palette and selected state', async ({ page }) => {
  const images = new Set();
  for (const time of ['day', 'sunset', 'night']) {
    await page.locator(`button[data-time="${time}"]`).click();
    await expect(page.locator('.viewer')).toHaveAttribute('data-time', time);
    await expect(page.locator(`button[data-time="${time}"]`)).toHaveAttribute('aria-pressed', 'true');
    images.add(await page.locator('#diorama').evaluate(canvas => canvas.toDataURL()));
  }
  expect(images.size).toBe(3);
});
test('every destination renders all lighting modes without errors', async ({ page }) => {
  const errors = [];
  const images = new Set();
  page.on('pageerror', error => errors.push(error.message));
  for (const scene of ['rio', 'amazon', 'salvador']) {
    await page.locator(`[data-scene="${scene}"]`).click();
    for (const time of ['day', 'sunset', 'night']) {
      await page.locator(`button[data-time="${time}"]`).click();
      await expect(page.locator('.landmark:visible')).toHaveCount(3);
      images.add(await page.locator('#diorama').evaluate(canvas => canvas.toDataURL()));
    }
  }
  expect(images.size).toBe(9);
  expect(errors).toEqual([]);
});
test('zoom is bounded and reset restores the opening composition', async ({ page }) => {
  for (let i = 0; i < 6; i++) await page.getByRole('button', { name: 'Zoom in', exact: true }).click();
  await expect(page.locator('#zoom-label')).toHaveText('160%');
  await expect(page.locator('#zoom-in')).toBeDisabled();
  await page.getByRole('button', { name: 'Reset view' }).click();
  await expect(page.locator('#zoom-label')).toHaveText('100%');
  for (let i = 0; i < 3; i++) await page.getByRole('button', { name: 'Zoom out', exact: true }).click();
  await expect(page.locator('#zoom-label')).toHaveText('70%');
  await expect(page.locator('#zoom-out')).toBeDisabled();
});
test('dragging changes the camera and Home restores it', async ({ page }) => {
  const before = await page.locator('#diorama').evaluate(canvas => canvas.toDataURL());
  const box = await page.locator('#diorama').boundingBox();
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down(); await page.mouse.move(box.x + box.width / 2 + 65, box.y + box.height / 2 + 20); await page.mouse.up();
  expect(await page.locator('#diorama').evaluate(canvas => canvas.toDataURL())).not.toBe(before);
  await page.locator('#diorama').focus(); await page.keyboard.press('Home');
  expect(await page.locator('#diorama').evaluate(canvas => canvas.toDataURL())).toBe(before);
});
test('labels can be hidden and restored', async ({ page }) => {
  await page.getByRole('button', { name: 'Hide landmarks' }).click();
  await expect(page.locator('.landmark:visible')).toHaveCount(0);
  await page.getByRole('button', { name: 'Show landmarks' }).click();
  await expect(page.locator('.landmark:visible')).toHaveCount(3);
});
test('reduced motion starts still and play can be paused again', async ({ page }) => {
  await expect(page.getByRole('button', { name: 'Play animation' })).toBeVisible();
  const before = await page.locator('#diorama').evaluate(canvas => canvas.toDataURL());
  await page.waitForTimeout(150);
  expect(await page.locator('#diorama').evaluate(canvas => canvas.toDataURL())).toBe(before);
  await page.getByRole('button', { name: 'Play animation' }).click();
  await expect(page.getByRole('button', { name: 'Pause animation' })).toBeVisible();
  await page.waitForTimeout(200);
  expect(await page.locator('#diorama').evaluate(canvas => canvas.toDataURL())).not.toBe(before);
  await page.getByRole('button', { name: 'Pause animation' }).click();
});
test('postcard download is a full-size PNG', async ({ page }) => {
  const promise = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Save postcard' }).click();
  const download = await promise;
  expect(download.suggestedFilename()).toBe('brasil-rio-day.png');
  const data = await fs.readFile(await download.path());
  expect(data.subarray(1, 4).toString()).toBe('PNG');
  expect(data.readUInt32BE(16)).toBe(1680); expect(data.readUInt32BE(20)).toBe(1120);
});
test('about dialog closes by keyboard and restores focus', async ({ page }) => {
  await page.locator('#about-open').click();
  await expect(page.locator('#info-dialog')).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(page.locator('#info-dialog')).not.toBeVisible();
  await expect(page.locator('#about-open')).toBeFocused();
});
test('mobile layout fits the viewport with usable controls', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  await page.locator('[data-scene="amazon"]').click();
  await expect(page.locator('#scene-title')).toHaveText('Amazônia');
  await page.locator('[data-time="night"]').click();
  await expect(page.locator('.viewer')).toHaveAttribute('data-time', 'night');
  await expect(page.locator('#zoom-in')).toBeInViewport();
});
test('capture the complete postcard collection', async ({ page }) => {
  await fs.mkdir('printscreens', { recursive: true });
  await page.screenshot({ path: 'printscreens/rio-day.png', fullPage: true });
  await page.locator('button[data-time="sunset"]').click();
  await page.screenshot({ path: 'printscreens/rio-sunset.png', fullPage: true, animations: 'disabled' });
  await page.locator('button[data-time="night"]').click();
  await page.screenshot({ path: 'printscreens/rio-night.png', fullPage: true, animations: 'disabled' });
  for (const id of ['amazon', 'salvador']) {
    await page.locator(`[data-scene="${id}"]`).click();
    await page.locator('button[data-time="day"]').click();
    await page.screenshot({ path: `printscreens/${id}.png`, fullPage: true, animations: 'disabled' });
  }
  await page.locator('[data-scene="rio"]').click();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: 'printscreens/mobile.png', fullPage: true });
});
