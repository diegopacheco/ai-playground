import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const port = Number(process.env.FRONTEND_PORT ?? 5191);

export default defineConfig({
  plugins: [react()],
  server: { port, strictPort: true },
});
