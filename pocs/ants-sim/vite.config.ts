import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  build: { chunkSizeWarningLimit: 1100 },
  server: { port: 5291, strictPort: true, host: "127.0.0.1" },
  preview: { port: 5291, strictPort: true, host: "127.0.0.1" },
});
