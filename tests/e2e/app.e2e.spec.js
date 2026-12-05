const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawn } = require('child_process');
const { test, expect } = require('@playwright/test');
const { _electron: electron } = require('playwright');

const APP_ROOT = path.resolve(__dirname, '..', '..');
const MODEL_SENTINEL = 'model sentinel';
const OUTPUT_SENTINEL = '# queue result sentinel';
const LEGACY_QUEUE_RUN = 'queue_20260101_000000';

// Inherited variables that could point the app or its backend at real data.
const DATA_LOCATION_ENV_VARS = [
  'DEEPSEEK_OCR_DATA_DIR',
  'DEEPSEEK_OCR_CACHE_DIR',
  'DEEPSEEK_OCR_MODEL_CACHE_DIR',
  'HF_HOME',
  'HF_HUB_CACHE',
  'TRANSFORMERS_CACHE'
];

// Every app instance gets its own throwaway profile and data root, so a test
// run can never read, migrate or delete the developer's real data.
function createIsolatedProfile() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'deepseek-ocr-e2e-profile-'));
  const userDataDir = path.join(root, 'user-data');
  const dataDir = path.join(root, 'data');
  fs.mkdirSync(userDataDir);
  return { root, userDataDir, dataDir };
}

function removeIsolatedProfile(profile) {
  try {
    fs.rmSync(profile.root, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
  } catch (error) {
    console.warn(`Could not remove temporary profile ${profile.root}: ${error.message}`);
  }
}

function buildLaunchArgs(userDataDir) {
  const args = [APP_ROOT, `--user-data-dir=${userDataDir}`];
  if (process.platform === 'linux') {
    // CI runners can have sandbox restrictions that prevent Electron from booting.
    args.push('--no-sandbox', '--disable-setuid-sandbox');
  }
  return args;
}

// dataDir === null launches without DEEPSEEK_OCR_DATA_DIR (platform default).
function buildLaunchEnv(dataDir) {
  const env = {
    ...process.env,
    DEEPSEEK_MOCK_BACKEND: '1',
    ELECTRON_DISABLE_SECURITY_WARNINGS: 'true'
  };
  // Some CI environments leak this variable, which makes Electron exit as Node.
  delete env.ELECTRON_RUN_AS_NODE;
  for (const name of DATA_LOCATION_ENV_VARS) {
    delete env[name];
  }
  if (dataDir) {
    env.DEEPSEEK_OCR_DATA_DIR = dataDir;
  }
  return env;
}

async function launchApp({ userDataDir, dataDir }) {
  const electronApp = await electron.launch({
    args: buildLaunchArgs(userDataDir),
    cwd: APP_ROOT,
    env: buildLaunchEnv(dataDir)
  });
  try {
    const window = await electronApp.firstWindow();
    await waitForConnected(window);
    return { electronApp, window };
  } catch (error) {
    await electronApp.close().catch(() => {});
    throw error;
  }
}

function createFixtures() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'deepseek-ocr-e2e-'));
  const imagePath = path.join(dir, 'sample.png');
  const pdfPath = path.join(dir, 'sample.pdf');

  // 1x1 transparent PNG
  fs.writeFileSync(
    imagePath,
    Buffer.from(
      'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAFhQJ/lQ1xXwAAAABJRU5ErkJggg==',
      'base64'
    )
  );

  // Minimal valid PDF
  const minimalPdf = [
    '%PDF-1.1',
    '1 0 obj',
    '<< /Type /Catalog /Pages 2 0 R >>',
    'endobj',
    '2 0 obj',
    '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
    'endobj',
    '3 0 obj',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R /Resources << >> >>',
    'endobj',
    '4 0 obj',
    '<< /Length 44 >>',
    'stream',
    'BT /F1 12 Tf 72 120 Td (Mock PDF Fixture) Tj ET',
    'endstream',
    'endobj',
    'xref',
    '0 5',
    '0000000000 65535 f ',
    '0000000010 00000 n ',
    '0000000060 00000 n ',
    '0000000117 00000 n ',
    '0000000222 00000 n ',
    'trailer',
    '<< /Root 1 0 R /Size 5 >>',
    'startxref',
    '315',
    '%%EOF'
  ].join('\n');
  fs.writeFileSync(pdfPath, minimalPdf, 'utf-8');

  return { dir, imagePath, pdfPath };
}

function removeDirQuietly(dirPath) {
  try {
    fs.rmSync(dirPath, { recursive: true, force: true });
  } catch (error) {
    // Best-effort cleanup only.
  }
}

async function invokeIpc(window, channel, payload) {
  const channelToMethod = {
    'load-model': 'loadModel',
    'perform-ocr': 'performOCR',
    'add-to-queue': 'addToQueue',
    'process-queue': 'processQueue',
    'get-queue-status': 'getQueueStatus'
  };
  const methodName = channelToMethod[channel];
  if (!methodName) {
    throw new Error(`Unsupported channel in E2E helper: ${channel}`);
  }

  return window.evaluate(
    async ({ apiMethod, channelPayload }) => {
      if (!window.appAPI || typeof window.appAPI[apiMethod] !== 'function') {
        throw new Error(`appAPI method not found: ${apiMethod}`);
      }
      return window.appAPI[apiMethod](channelPayload);
    },
    { apiMethod: methodName, channelPayload: payload }
  );
}

async function waitForConnected(window) {
  await expect
    .poll(
      async () =>
        window.evaluate(async () => {
          const startupStatus = await window.appAPI.getStartupStatus();
          return {
            state: startupStatus?.state || 'unknown',
            message: startupStatus?.message || ''
          };
        }),
      { timeout: 50000 }
    )
    .toMatchObject({ state: 'ready' });

  // Best-effort status refresh to update renderer badges before UI interactions.
  await window.evaluate(async () => {
    try {
      await Promise.race([
        window.appAPI.checkServerStatus(),
        new Promise((resolve) => setTimeout(resolve, 3000))
      ]);
    } catch (error) {
      // Startup readiness is the source of truth for test setup.
    }
  });
}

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

function writeFileEnsuringDir(filePath, content) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, content);
}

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

// For launches that must exit on their own; collects stdout and stderr.
function runElectronUntilExit({ args, env }) {
  return new Promise((resolve, reject) => {
    const child = spawn(require('electron'), args, {
      cwd: APP_ROOT,
      env,
      stdio: ['ignore', 'pipe', 'pipe']
    });
    let output = '';
    child.stdout.on('data', (chunk) => { output += chunk; });
    child.stderr.on('data', (chunk) => { output += chunk; });
    const timer = setTimeout(() => {
      child.kill();
      reject(new Error(`Electron did not exit within 30 s:\n${output}`));
    }, 30000);
    child.on('error', (error) => {
      clearTimeout(timer);
      reject(error);
    });
    child.on('exit', (code, signal) => {
      clearTimeout(timer);
      resolve({ code, signal, output });
    });
  });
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
