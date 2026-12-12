import { test, expect } from '@playwright/test'

test.beforeEach(async ({ page }) => {
  await page.goto('./')
  await expect(page.locator('body')).toHaveClass('ready')
  await page.evaluate(() => document.fonts.ready)
})

test('recruit, travel, resume battle and win before the deadline', async ({ page }) => {
  const press = (name) => page.getByRole('button', { name, exact: true }).click()
  const action = (name) => page.locator('footer button').filter({ hasText: name }).click()
  const shot = (name) =>
    process.env.CAPTURE &&
    (name === 'route' ? page : page.locator('dialog')).screenshot({
      path: 'printscreens/' + name + '.png',
    })
  await press('Castle')
  await action('Travel to castle')
  await press('Move')
  await expect(page.locator('dialog h2')).toHaveText('Highcourt')
  await shot('castle')
  await action('Knights')
  await action('Knights')
  await action('Archers')
  await press('Close')
  await press('End Turn')
  await press('Quest')
  await shot('quest')
  await action('Plan route to keep')
  await expect(page.locator('#route')).toContainText('Emerald Drake')
  await shot('route')
  await press('Move')
  await action('Arc bolt')
  await page.reload()
  await expect(page.locator('dialog')).toContainText('Round 2')
  await shot('battle')
  await action('Guard')
  await action('Attack')
  await action('Attack')
  await action('Continue')
  await press('End Turn')
  await press('Spells')
  await shot('spells')
  await action('Ward')
  await press('Quest')
  await action('Plan route to keep')
  await press('Move')
  await expect(page.locator('dialog h2')).toHaveText('Black Keep')
  for (let round = 1; round <= 12; round++) {
    if ((await page.locator('dialog h2').innerText()) === 'Victory') break
    await action(round % 3 === 2 ? 'Guard' : 'Attack')
  }
  await expect(page.locator('dialog h2')).toHaveText('Victory')
  await shot('victory')
  await action('New campaign')
  await expect(page.locator('#date')).toContainText('Day 1 / 14')
  await expect(page.locator('#army')).toContainText('12')
})

test('map picks up treasure and persists gold and sound', async ({ page }) => {
  await page.locator('#map').click({ position: { x: 580, y: 280 } })
  await expect(page.locator('#route')).toContainText('Treasure')
  await page.locator('#go').click()
  await expect(page.locator('#stock')).toContainText('3,300')
  await page.locator('#sound').click()
  await page.reload()
  await expect(page.locator('#sound')).toHaveAttribute('aria-pressed', 'false')
  await expect(page.locator('#stock')).toContainText('3,300')
  for (const id of ['hero', 'menu']) {
    await page.locator('#' + id).click()
    if (process.env.CAPTURE)
      await page.locator('dialog').screenshot({ path: 'printscreens/' + id + '.png' })
    await page.keyboard.press('Escape')
  }
})

test.describe('touch', () => {
  test.use({ hasTouch: true, isMobile: true, viewport: { width: 390, height: 844 } })
  test('tap a chest, move, inspect troops, zoom and advance the day', async ({ page }) => {
    await page.locator('#map').tap({ position: { x: 303, y: 190 } })
    await expect(page.locator('#route')).toContainText('Treasure')
    await page.locator('#go').tap()
    await expect(page.locator('#stock')).toContainText('3,300')
    await page.locator('#plus').tap()
    await expect(page.locator('#minus')).toBeEnabled()
    await page.locator('#mini').tap()
    await page.locator('#center').tap()
    await page.locator('#army button').last().tap()
    await expect(page.locator('dialog')).toContainText('Mages')
    if (process.env.CAPTURE) await page.locator('dialog').screenshot({ path: 'printscreens/army.png' })
    await page.locator('#close').tap()
    await page.locator('#end').tap()
    await expect(page.locator('#date')).toContainText('Day 2')
  })
})
