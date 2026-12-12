import { defineConfig } from '@playwright/test'
import { readFileSync } from 'node:fs'
const port = readFileSync('scripts/ports.env', 'utf8').trim().split('=')[1]
const baseURL = process.env.GAME_URL || 'http://localhost:' + port
export default defineConfig({
  testDir: 'tests',
  testMatch: '*.spec.js',
  use: {
    baseURL,
    viewport: { width: 1440, height: 900 },
    launchOptions: { args: ['--enable-unsafe-swiftshader'] },
  },
  webServer: process.env.GAME_URL
    ? undefined
    : {
        command: 'node node_modules/vite/bin/vite.js preview --port ' + port + ' --strictPort',
        url: baseURL,
        reuseExistingServer: true,
      },
})
