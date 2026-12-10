import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { tanstackRouter } from "@tanstack/router-plugin/vite";

function port(name: string): number {
  const value = process.env[name];
  if (!value) throw new Error(`${name} is required, start the app with scripts/start-all.sh`);
  return Number(value);
}

export default defineConfig(({ command }) => ({
  plugins: [tanstackRouter({ target: "react", autoCodeSplitting: true }), react()],
  server:
    command === "serve"
      ? {
          port: port("FRONTEND_PORT"),
          strictPort: true,
          fs: { allow: [".."] },
          proxy: { "/api": `http://localhost:${port("BACKEND_PORT")}` },
        }
      : undefined,
}));
