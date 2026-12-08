const fs = require('fs');
const path = require('path');
const { test, expect } = require('@playwright/test');
const {
  buildLaunchArgs,
  buildLaunchEnv,
  chooseFilesInApp,
  createFixtures,
  createIsolatedProfile,
  invokeIpc,
  launchApp,
  removeDirQuietly,
  removeIsolatedProfile,
  runElectronUntilExit,
  writeFileEnsuringDir
} = require('./helpers');

const MODEL_SENTINEL = 'model sentinel';
const OUTPUT_SENTINEL = '# queue result sentinel';
const LEGACY_QUEUE_RUN = 'queue_20260101_000000';

test.describe('DeepSeek OCR Electron E2E', () => {
  let electronApp;
  let window;
  let fixtures;
  let profile;

  test.beforeEach(async () => {
    fixtures = createFixtures();
    profile = createIsolatedProfile();
    ({ electronApp, window } = await launchApp(profile));
  });

  test.afterEach(async () => {
    if (electronApp) {
      await electronApp.close();
      electronApp = null;
    }
    if (profile) {
      removeIsolatedProfile(profile);
      profile = null;
    }
    if (fixtures) {
      removeDirQuietly(fixtures.dir);
      fixtures = null;
    }
  });

  test('test runs keep the window hidden and never take the keyboard', async () => {
    test.skip(process.env.DEEPSEEK_OCR_E2E_SHOW_WINDOW === '1', 'the window was asked to be shown');
    const state = await electronApp.evaluate(({ app, BrowserWindow }) => ({
      windows: BrowserWindow.getAllWindows().map((win) => ({ visible: win.isVisible(), focused: win.isFocused() })),
      // On macOS the app runs as an accessory: no Dock icon, never the active app.
      dockVisible: process.platform === 'darwin' ? app.dock.isVisible() : null
    }));
    expect(state).toEqual({
      windows: [{ visible: false, focused: false }],
      dockVisible: process.platform === 'darwin' ? false : null
    });
    // The page still lays out and runs: Playwright drives it without a visible window.
    await expect(window.locator('#load-model-btn')).toBeVisible();
  });

  test('loads model from UI and reflects status', async () => {
    await window.locator('#load-model-btn').click();
    await expect
      .poll(() =>
        window.evaluate(() => document.getElementById('model-status')?.textContent || '')
      )
      .toContain('Loaded');
  });

  test('runs OCR operations for image and PDF through IPC', async () => {
    const modelResult = await invokeIpc(window, 'load-model');
    expect(modelResult.success).toBeTruthy();

    const imageResult = await invokeIpc(window, 'perform-ocr', {
      imagePath: fixtures.imagePath,
      promptType: 'document',
      baseSize: 1024,
      imageSize: 640,
      cropMode: true
    });
    expect(imageResult.success).toBeTruthy();
    expect(imageResult.data.status).toBe('success');
    expect(imageResult.data.result).toContain('Mock');

    const pdfResult = await invokeIpc(window, 'perform-ocr', {
      imagePath: fixtures.pdfPath,
      promptType: 'document',
      baseSize: 1024,
      imageSize: 640,
      cropMode: true
    });
    expect(pdfResult.success).toBeTruthy();
    expect(pdfResult.data.status).toBe('success');
    expect(pdfResult.data.page_texts).toHaveLength(3);
  });

  test('shows searchable PDF save action after PDF OCR', async () => {
    await chooseFilesInApp(electronApp, window, [fixtures.pdfPath]);
    await window.evaluate(async (pdfPath) => {
      if (typeof window.loadImage !== 'function') {
        throw new Error('Renderer loadImage helper is unavailable');
      }
      await window.loadImage(pdfPath);
    }, fixtures.pdfPath);

    await window.locator('#ocr-btn').click();

    await expect(window.locator('#download-searchable-pdf-btn')).toBeVisible();
    await expect(window.locator('#download-searchable-pdf-btn')).toHaveText('Save Searchable PDF');
  });

  test('processes mixed queue and reports page progress detail', async () => {
    const addResult = await invokeIpc(window, 'add-to-queue', {
      filePaths: [fixtures.imagePath, fixtures.pdfPath],
      promptType: 'document',
      baseSize: 1024,
      imageSize: 640,
      cropMode: true
    });
    expect(addResult.success).toBeTruthy();
    expect(addResult.data.added).toBe(2);

    const processPromise = invokeIpc(window, 'process-queue');

    await expect
      .poll(async () => {
        const status = await invokeIpc(window, 'get-queue-status');
        if (!status.success) {
          return '';
        }
        const active = status.data.items.find((item) => item.status === 'processing');
        return active?.progress_detail || '';
      })
      .toMatch(/Page \d+\/\d+/);

    const processResult = await processPromise;
    expect(processResult.success).toBeTruthy();
    expect(processResult.data.total).toBe(2);

    const finalStatus = await invokeIpc(window, 'get-queue-status');
    expect(finalStatus.success).toBeTruthy();
    expect(finalStatus.data.completed).toBe(2);
  });
});

// The pre-2.1 layout: app data in <userData>/cache next to Chromium's HTTP cache
// in <userData>/Cache/Cache_Data (one folder on case-insensitive file systems).
function seedLegacyProfile(userDataDir) {
  writeFileEnsuringDir(path.join(userDataDir, 'cache', 'models', 'sentinel.bin'), MODEL_SENTINEL);
  writeFileEnsuringDir(path.join(userDataDir, 'cache', 'outputs', LEGACY_QUEUE_RUN, 'result.md'), OUTPUT_SENTINEL);
  writeFileEnsuringDir(path.join(userDataDir, 'Cache', 'Cache_Data', 'f_000001'), 'cached page image');
}

function expectSentinelsAt(dataRoot) {
  expect(fs.readFileSync(path.join(dataRoot, 'models', 'sentinel.bin'), 'utf-8')).toBe(MODEL_SENTINEL);
  expect(fs.readFileSync(path.join(dataRoot, 'outputs', LEGACY_QUEUE_RUN, 'result.md'), 'utf-8')).toBe(OUTPUT_SENTINEL);
}

function expectMigratedProfile({ userDataDir, dataRoot }) {
  expectSentinelsAt(dataRoot);
  expect(fs.existsSync(path.join(userDataDir, 'cache', 'models'))).toBe(false);
  expect(fs.existsSync(path.join(userDataDir, 'cache', 'outputs'))).toBe(false);
  expect(fs.existsSync(path.join(userDataDir, 'Cache', 'Cache_Data'))).toBe(false);
}

// Two full launches, checking the profile while each instance is running and
// after it quits. Chromium creates its network context on every launch, which
// is when pre-2.1 builds deleted the app data that sat next to Cache/Cache_Data.
async function launchTwiceAndCheck({ profile, dataDir, check }) {
  for (let launch = 1; launch <= 2; launch += 1) {
    const { electronApp } = await launchApp({ userDataDir: profile.userDataDir, dataDir });
    try {
      check();
      expect(fs.existsSync(path.join(profile.userDataDir, 'electron-session'))).toBe(true);
    } finally {
      await electronApp.close();
    }
    check();
  }
}

test.describe('Profile data root and single instance', () => {
  let profile;

  test.beforeEach(() => {
    profile = createIsolatedProfile();
  });

  test.afterEach(() => {
    if (profile) {
      removeIsolatedProfile(profile);
      profile = null;
    }
  });

  test('moves legacy data into DEEPSEEK_OCR_DATA_DIR and keeps it across launches', async () => {
    seedLegacyProfile(profile.userDataDir);

    await launchTwiceAndCheck({
      profile,
      dataDir: profile.dataDir,
      check: () => expectMigratedProfile({ userDataDir: profile.userDataDir, dataRoot: profile.dataDir })
    });

    const record = JSON.parse(fs.readFileSync(path.join(profile.userDataDir, '.data-root-migrated.json'), 'utf-8'));
    expect(record.schema).toBe(1);
    expect(fs.realpathSync(record.to)).toBe(fs.realpathSync(profile.dataDir));
  });

  test('uses <userData>/ocr-data as the default data root on macOS', async () => {
    test.skip(process.platform !== 'darwin', 'only the macOS default data root lies inside the profile');
    seedLegacyProfile(profile.userDataDir);
    const dataRoot = path.join(profile.userDataDir, 'ocr-data');

    await launchTwiceAndCheck({
      profile,
      dataDir: null,
      check: () => expectMigratedProfile({ userDataDir: profile.userDataDir, dataRoot })
    });
  });

  test('Chromium no longer deletes app data next to its legacy cache folder', async () => {
    // Keep the data at the pre-2.1 location (= Chromium's Cache folder on
    // case-insensitive file systems): only the sessionData move protects it.
    seedLegacyProfile(profile.userDataDir);
    const legacyRoot = path.join(profile.userDataDir, 'cache');

    await launchTwiceAndCheck({
      profile,
      dataDir: legacyRoot,
      check: () => expectSentinelsAt(legacyRoot)
    });
  });

  test('a second instance hands over to the first and changes nothing', async () => {
    const { electronApp, window } = await launchApp(profile);
    try {
      // Legacy data that appears after the first instance migrated: only the
      // primary instance may move data, so the second one must leave it alone.
      const lateModel = path.join(profile.userDataDir, 'cache', 'models', 'late.bin');
      writeFileEnsuringDir(lateModel, 'late');

      const second = await runElectronUntilExit({
        args: buildLaunchArgs(profile.userDataDir),
        env: buildLaunchEnv(profile.dataDir)
      });

      expect(second.code, second.output).toBe(0);
      expect(fs.existsSync(lateModel)).toBe(true);
      expect(fs.existsSync(path.join(profile.dataDir, 'models', 'late.bin'))).toBe(false);
      const startupStatus = await window.evaluate(() => window.appAPI.getStartupStatus());
      expect(startupStatus.state).toBe('ready');
    } finally {
      await electronApp.close();
    }
  });

  test('refuses a mock-backend run whose data root is outside the temporary profile', async () => {
    test.skip(process.platform === 'darwin', 'the macOS default data root lies inside the profile');
    // Without DEEPSEEK_OCR_DATA_DIR the Windows/Linux default data root is
    // outside --user-data-dir. Point that default into the temporary root too,
    // so even a broken guard could not reach the real data root.
    const env = buildLaunchEnv(null);
    env.LOCALAPPDATA = path.join(profile.root, 'local-app-data');
    env.XDG_DATA_HOME = path.join(profile.root, 'xdg-data');

    const result = await runElectronUntilExit({ args: buildLaunchArgs(profile.userDataDir), env });

    expect(result.code, result.output).toBe(1);
    expect(result.output).toContain('requires DEEPSEEK_OCR_DATA_DIR');
    expect(fs.existsSync(path.join(env.LOCALAPPDATA, 'deepseek-ocr-client'))).toBe(false);
    expect(fs.existsSync(path.join(env.XDG_DATA_HOME, 'deepseek-ocr-client'))).toBe(false);
    expect(fs.existsSync(path.join(profile.userDataDir, '.data-root-migrated.json'))).toBe(false);
  });
});
