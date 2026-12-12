import { test,expect } from '@playwright/test'

test.use({isMobile:true,hasTouch:true,viewport:{width:390,height:844},deviceScaleFactor:2})

test('fly and land with touch controls after rotating the phone',async ({page})=>{
  test.setTimeout(60000)
  const errors = []
  page.on('pageerror',e=>errors.push(e.message))
  await page.goto('./')
  await page.getByText('F-15 Eagle').tap()
  await page.getByTitle('Cobalt').tap()
  await page.locator('#fly').tap()
  const button = code => page.locator('[data-input="'+code+'"]')
  await expect(page.locator('#alert')).toContainText('Fire')
  const session = await page.context().newCDPSession(page)
  async function hold(...codes) {
    const touchPoints = []
    for(const code of codes) {
      const {x,y,width,height} = await button(code).boundingBox()
      touchPoints.push({x:x+width/2,y:y+height/2,id:touchPoints.length})
      await session.send('Input.dispatchTouchEvent',{type:'touchStart',touchPoints})
    }
  }
  const release = () => session.send('Input.dispatchTouchEvent',{type:'touchEnd',touchPoints:[]})
  await expect(page.locator('#aim')).toHaveClass(/locked/)
  await hold('Space')
  await expect(page.locator('#info')).toContainText(/Drones\s+[1-9]/)
  await release()
  await page.screenshot({path:'.run/phone-flight.png'})
  await button('KeyG').tap()
  await expect(page.locator('#instruments')).toContainText('Gear down')
  await button('KeyC').tap()
  await page.setViewportSize({width:844,height:390})
  await button('KeyC').tap()
  await page.screenshot({path:'.run/wide-flight.png'})
  await button('KeyL').tap()
  await expect(page.locator('#alert')).toContainText('Landed',{timeout:40000})
  await hold('KeyW','ArrowUp')
  await expect(page.locator('#instruments')).toContainText(/[1-9]\d* m AGL/)
  await release()
  await page.locator('#pause').tap()
  await page.locator('#back').tap()
  await expect(page.getByTitle('Cobalt')).toHaveAttribute('aria-pressed','true')
  expect(errors).toEqual([])
})
