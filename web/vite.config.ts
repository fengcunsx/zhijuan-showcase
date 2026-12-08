import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev server proxies /api to a running `novelagi-web` (or web_host/testing_server.py).
const backend = process.env.NOVELAGI_WEB_BACKEND ?? "http://127.0.0.1:8765";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true,
    proxy: { "/api": { target: backend, changeOrigin: true } },
  },
  build: { outDir: "dist", emptyOutDir: true },
});
