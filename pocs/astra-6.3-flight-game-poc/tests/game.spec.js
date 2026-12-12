import { test,expect } from '@playwright/test'

test('select, repaint, fly and return',async ({page})=>{
  const errors = []
  page.on('pageerror',e=>errors.push(e.message))
  page.on('console',m=>{if(m.type()==='error') errors.push(m.text())})
  await page.goto('./')
  await expect(page.locator('#fly')).toBeEnabled()
  await page.screenshot({path:'.run/hangar.png'})
  for(const name of ['Falcon','Eagle','Raptor']) {
    await page.getByRole('button',{name:new RegExp(name)}).click()
    await expect(page.locator('#name')).toHaveText(name)
  }
  await page.getByTitle('Cobalt').click()
  await page.locator('#fly').click()
  await expect(page.locator('#instruments')).toContainText('AGL')
  await page.screenshot({path:'.run/flight.png'})
  await page.keyboard.down('Space')
  await expect(page.locator('#info')).toContainText(/Drones\s+1/)
  await page.keyboard.up('Space')
  await page.keyboard.press('l')
  await expect(page.locator('#alert')).toContainText('Final approach')
  await page.keyboard.press('Escape')
  await page.locator('#back').click()
  await expect(page.getByTitle('Cobalt')).toHaveAttribute('aria-pressed','true')
  expect(errors).toEqual([])
})

test('guided landing rolls to a stop and allows takeoff', async ({page})=>{
  test.setTimeout(60000)
  await page.setViewportSize({width:900,height:600})
  await page.goto('./')
  await page.getByText('F-16 Falcon').click()
  await page.locator('#fly').click()
  await page.keyboard.press('l')
  await expect(page.locator('#alert')).toContainText('Landed',{timeout:45000})
  await expect(page.locator('#instruments')).toContainText(/^0 m\/s/,{timeout:9000})
  await page.screenshot({path:'.run/landed.png'})
  await page.keyboard.down('ArrowUp')
  await page.keyboard.down('w')
  await expect(page.locator('#alert')).not.toContainText('Landed')
  await expect(page.locator('#instruments')).toContainText(/[1-9]\d* m AGL/)
})
