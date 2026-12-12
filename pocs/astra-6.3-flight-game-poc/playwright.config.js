import {defineConfig} from '@playwright/test'
import {readFileSync} from 'node:fs'
const port = readFileSync('scripts/ports.env','utf8').trim().split('=')[1]
export default defineConfig({
  testDir:'tests',
  testMatch:'*.spec.js',
  use:{baseURL:process.env.GAME_URL || 'http://localhost:'+port,viewport:{width:1440,height:900},headless:true}
})
