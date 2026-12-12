import {test,expect} from '@playwright/test'

test('fit a phone and a wide screen', async ({page})=>{
  for(const [width,height] of [[390,844],[1366,768]]) {
    await page.setViewportSize({width,height})
    await page.goto('./')
    await expect(page.locator('#fly')).toBeEnabled()
    await page.screenshot({path:'.run/'+width+'.png'})
    for(const item of ['#fly','#colors button','#help','.card']) {
      for(const button of await page.locator(item).all()) await expect(button).toBeInViewport({ratio:1})
    }
  }
})
