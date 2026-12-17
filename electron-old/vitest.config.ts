// Keep the root-level validation command out of local datasets and build caches.
export default {
  test: {
    include: ['electron/src/**/*.test.{ts,tsx}', 'electron/electron-src/**/*.test.ts', 'electron/e2e/**/*.test.mjs'],
    exclude: ['**/node_modules/**', '**/dist/**', '**/dist-electron/**'],
  },
};
