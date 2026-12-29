import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "e2e",
  timeout: 45_000,
  expect: { timeout: 3000 },
  reporter: "list",
  use: { baseURL: process.env.NOTES_URL ?? "http://localhost:5311", headless: true, viewport: { width: 960, height: 600 } },
});
