import { test, expect } from '@playwright/test'

for (const [name, width, height] of [
  ['desktop', 1440, 900],
  ['phone', 390, 844],
  ['landscape', 844, 390],
]) {
  test(name + ' keeps the map and turn controls visible', async ({ page }) => {
    page.on('pageerror', (err) => console.log(err))
    await page.setViewportSize({ width, height })
    await page.goto('./')
    await expect(page.locator('.ready')).toHaveCount(1)
    await page.evaluate(() => document.fonts.ready)
    if (process.env.CAPTURE) await page.screenshot({ path: 'printscreens/' + name + '.png' })
    await expect(page.locator('#end')).toBeInViewport({ ratio: 1 })
    await expect(page.locator('#map')).toBeVisible()
    expect(await page.evaluate(() => document.body.scrollWidth)).toBe(width)
  })
}

test('short screens and tablets keep the turn button and resources reachable', async ({ page }) => {
  await page.goto('./')
  await expect(page.locator('body')).toHaveClass('ready')
  await page.evaluate(() => document.fonts.ready)
  for (const [width, height] of [
    [320, 568],
    [568, 320],
    [640, 360],
    [768, 1024],
    [1024, 768],
    [1366, 768],
    [1280, 720],
    [820, 600],
    [1920, 1080],
  ]) {
    await page.setViewportSize({ width, height })
    for (const selector of ['#end', '#stock', '#menu', '#hero', '#quest']) {
      await expect(page.locator(selector), width + 'x' + height + ' ' + selector).toBeInViewport({
        ratio: 0.99,
        timeout: 1000,
      })
    }
  }
})
