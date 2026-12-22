import { defineConfig } from "@playwright/test";
import { port } from "./ports";

export default defineConfig({
  testDir: "./e2e",
  workers: 1,
  reporter: "list",
  use: { baseURL: `http://127.0.0.1:${port("frontend")}`, headless: true, viewport: { width: 1360, height: 900 } },
});
