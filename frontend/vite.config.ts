import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` proxies the bridge (mami-lab serve, default port 8000) so the dev UI talks to it same-origin.
const BRIDGE = process.env.MAMI_BRIDGE ?? "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  base: "./", // relative asset URLs: the same build works from the bridge and from a static HF Space
  server: {
    host: true,
    proxy: {
      "/ws": { target: BRIDGE, ws: true },
      "/video": { target: BRIDGE, ws: true },
      "/api": BRIDGE,
      "/assets/urdf": BRIDGE,
    },
  },
  build: { outDir: "dist", chunkSizeWarningLimit: 2500, sourcemap: false },
});
