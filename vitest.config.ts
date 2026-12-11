import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    include: ["tests/**/*.test.ts"],
    // Session fixtures change cwd; worker threads do not support process.chdir.
    pool: "forks",
    setupFiles: ["./vitest.setup.ts"],
  },
});
