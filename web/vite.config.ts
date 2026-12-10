/// <reference types="vitest/config" />
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// scripts/vite.mjs runs Vite through a '#'-free symlink (the repo path contains
// '#', which Vite cannot handle) and passes it as ESG_WEB_ROOT.
const root = process.env.ESG_WEB_ROOT || undefined;

// The FastAPI app serves web/dist in production; in dev, Vite forwards /api to it.
export default defineConfig({
  root,
  plugins: [react()],
  resolve: { preserveSymlinks: Boolean(root) },
  server: {
    port: 5173,
    proxy: {
      '/api': { target: 'http://localhost:8000', changeOrigin: true },
    },
  },
  build: { outDir: 'dist', emptyOutDir: true, sourcemap: true },
  test: { environment: 'node', include: ['src/**/*.test.{ts,tsx}'] },
});
