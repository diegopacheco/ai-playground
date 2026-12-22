import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  base: "./",
  plugins: [react()],
  build: { chunkSizeWarningLimit: 1100 },
  server: { strictPort: true, host: "127.0.0.1" },
  preview: { strictPort: true, host: "127.0.0.1" },
});
