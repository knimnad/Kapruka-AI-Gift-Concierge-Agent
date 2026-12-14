import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  // polling: file-change events are sometimes lost in synced folders (OneDrive), so the dev server served old code
  server: { port: 5173, strictPort: true, watch: { usePolling: true, interval: 300 } },
});
