import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { tanstackRouter } from "@tanstack/router-plugin/vite";

const backendPort = process.env.BACKEND_PORT ?? "8787";
const frontendPort = Number(process.env.FRONTEND_PORT ?? "5191");

export default defineConfig({
  plugins: [tanstackRouter({ target: "react", autoCodeSplitting: true }), react()],
  server: {
    port: frontendPort,
    strictPort: true,
    proxy: { "/api": `http://localhost:${backendPort}` },
  },
  preview: {
    port: frontendPort,
    strictPort: true,
    proxy: { "/api": `http://localhost:${backendPort}` },
  },
});
