const { defineConfig } = require('@playwright/test');

module.exports = defineConfig({
  testDir: './tests/e2e',
  timeout: 180000,
  expect: {
    timeout: 20000
  },
  fullyParallel: false,
  workers: 1,
  retries: process.env.CI ? 1 : 0,
  // Kept for failed tests only (test-results/, and in the HTML report). Electron
  // windows are traced by launchApp in tests/e2e/helpers.js, which reads this.
  use: {
    trace: 'retain-on-failure'
  },
  // In CI the HTML report (playwright-report/) is uploaded when a run fails.
  reporter: process.env.CI
    ? [['list'], ['github'], ['html', { open: 'never' }]]
    : [['list']]
});
