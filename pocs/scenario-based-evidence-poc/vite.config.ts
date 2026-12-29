import { tanstackRouter } from "@tanstack/router-plugin/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [tanstackRouter({ target: "react", autoCodeSplitting: false, quoteStyle: "double", semicolons: true }), react()],
  server: { strictPort: true, host: "127.0.0.1" },
  preview: { strictPort: true, host: "127.0.0.1" },
});
