import { tanstackRouter } from "@tanstack/router-plugin/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { port } from "./ports.ts";

const proxy = { "/api": `http://127.0.0.1:${port("backend")}` };

export default defineConfig({
  plugins: [tanstackRouter({ target: "react" }), react()],
  server: { host: "127.0.0.1", port: port("frontend"), strictPort: true, proxy },
});
