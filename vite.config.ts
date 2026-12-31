import { defineConfig } from "vitest/config";

export default defineConfig({
  server: {
    port: 3610,
    strictPort: false,
  },
  test: {
    include: ["test/**/*.test.ts"],
    exclude: ["build/**", "dist/**", "node_modules/**"],
  },
});
