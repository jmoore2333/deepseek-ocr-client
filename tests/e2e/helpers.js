// Shared e2e helpers. Every app launch gets a throwaway profile and data root,
// so a test run never reads, migrates or deletes the developer's real data.
const fs = require('fs');
const http = require('http');
const os = require('os');
const path = require('path');
const { spawn } = require('child_process');
const { expect, test } = require('@playwright/test');
const { _electron: electron } = require('playwright');

const APP_ROOT = path.resolve(__dirname, '..', '..');
const DISCOVERY_FILE_NAME = 'backend.json';

// 1x1 transparent PNG
const PNG_1X1 = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAFhQJ/lQ1xXwAAAABJRU5ErkJggg==',
  'base64'
);

// Inherited variables that could point the app or its backend at real data.
const DATA_LOCATION_ENV_VARS = [
  'DEEPSEEK_OCR_DATA_DIR',
  'DEEPSEEK_OCR_CACHE_DIR',
  'DEEPSEEK_OCR_MODEL_CACHE_DIR',
  'DEEPSEEK_OCR_DISCOVERY_FILE',
  'HF_HOME',
  'HF_HUB_CACHE',
  'TRANSFORMERS_CACHE'
];
// Backend identity and mock switches: each test sets what it needs.
const BACKEND_ENV_VARS = [
  'DEEPSEEK_OCR_HOST',
  'DEEPSEEK_OCR_PORT',
  'DEEPSEEK_OCR_API_TOKEN',
  'DEEPSEEK_OCR_INSTANCE_ID',
  'MOCK_BACKEND_PORT',
  'MOCK_WRONG_INSTANCE',
  'MOCK_DOCUMENT_MARKDOWN_FILE',
  'MOCK_DOCUMENT_FIGURES_DIR',
  'MOCK_BIND_ERROR_ONCE_FILE',
  'MOCK_IMPORT_ERROR_ONCE_FILE',
  'MOCK_STARTUP_DELAY_MS',
  'MOCK_MODEL_LOAD_HOLD_FILE',
  'MOCK_OCR_RESPONSE_FILE',
  'MOCK_OCR_ERROR_MESSAGE',
  'MOCK_REQUEST_LOG_FILE',
  'MOCK_LOAD_ERROR_CODE',
  'MOCK_SLOW_DOWNLOAD',
  'MOCK_TESSERACT_MISSING',
  'MOCK_TESSERACT_FAILURE',
  'MOCK_INFERENCE_HOLD_FILE',
  'MOCK_PDF_PAGES',
  // Limits the backend (and the mock) read: a value from the developer's shell would change the results.
  'DEEPSEEK_OCR_MAX_UPLOAD_MB',
  'DEEPSEEK_OCR_MAX_NEW_TOKENS',
  'DEEPSEEK_OCR_MAX_NEW_TOKENS_OTHER',
  'DEEPSEEK_OCR_MAX_NEW_TOKENS_MPS',
  'DEEPSEEK_OCR_PDF_MAX_NEW_TOKENS',
  'DEEPSEEK_OCR_PDF_FAST_MODE',
  'DEEPSEEK_OCR_PDF_RENDER_DPI',
  'DEEPSEEK_OCR_PDF_MIN_SIDE',
  'DEEPSEEK_OCR_PDF_MAX_SIDE',
  'DEEPSEEK_OCR_PDF_MAX_PAGES',
  'DEEPSEEK_OCR_MAX_IMAGE_PIXELS',
  'DEEPSEEK_OCR_MAX_IMAGE_SIDE',
  'DEEPSEEK_OCR_MAX_QUEUE_ITEMS',
  'DEEPSEEK_OCR_MAX_QUEUE_MB',
  'DEEPSEEK_OCR_SEARCHABLE_PDF_MAX_PAGES',
  'DEEPSEEK_OCR_TESSERACT_LANG'
];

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
function buildLaunchEnv(dataDir, extraEnv = {}) {
  const env = {
    ...process.env,
    DEEPSEEK_MOCK_BACKEND: '1',
    ELECTRON_DISABLE_SECURITY_WARNINGS: 'true',
    // The window stays hidden and never takes the keyboard (main.js);
    // DEEPSEEK_OCR_E2E_SHOW_WINDOW=1 shows it, to watch a test run.
    DEEPSEEK_OCR_BACKGROUND_WINDOW: process.env.DEEPSEEK_OCR_E2E_SHOW_WINDOW === '1' ? '' : '1'
  };
  // Some CI environments leak this variable, which makes Electron exit as Node.
  delete env.ELECTRON_RUN_AS_NODE;
  for (const name of [...DATA_LOCATION_ENV_VARS, ...BACKEND_ENV_VARS]) {
    delete env[name];
  }
  if (dataDir) {
    env.DEEPSEEK_OCR_DATA_DIR = dataDir;
  }
  return { ...env, ...extraEnv };
}

async function waitForStartupState(window, state, timeout = 50000) {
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
      { timeout }
    )
    .toMatchObject({ state });
}

async function waitForConnected(window) {
  await waitForStartupState(window, 'ready');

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

// The ElectronApplication of each launched window, for helpers that need the
// main process but are handed only the window (invokeIpc).
const electronAppByWindow = new WeakMap();

// The test's `use.trace` mode (playwright.config.js), or 'off' outside a test.
function configuredTraceMode() {
  try {
    const option = test.info().project.use.trace;
    return (option && typeof option === 'object' ? option.mode : option) || 'off';
  } catch (error) {
    return 'off';
  }
}

let traceCount = 0;

// Playwright records traces for the browser contexts it creates itself, not for
// Electron windows: trace each app here. With 'retain-on-failure' the trace is
// kept (and attached to the report) only when the test failed by the time the
// app is closed, which the specs do in afterEach.
async function traceApp(electronApp) {
  const mode = configuredTraceMode();
  if (!['on', 'retain-on-failure'].includes(mode)) {
    return;
  }
  const testInfo = test.info();
  const context = electronApp.context();
  await context.tracing.start({ title: testInfo.title, screenshots: true, snapshots: true });
  const close = electronApp.close.bind(electronApp);
  electronApp.close = async () => {
    electronApp.close = close;
    try {
      if (mode === 'on' || testInfo.status !== testInfo.expectedStatus) {
        traceCount += 1;
        const tracePath = testInfo.outputPath(`electron-trace-${traceCount}.zip`);
        await context.tracing.stop({ path: tracePath });
        testInfo.attachments.push({ name: 'trace', path: tracePath, contentType: 'application/zip' });
      } else {
        await context.tracing.stop();
      }
    } catch (error) {
      // The app is already gone (a crash test); there is no trace to keep.
    }
    return close();
  };
}

// env: extra environment for the app (and so for the mock backend).
async function launchApp({ userDataDir, dataDir, env = {}, waitForReady = true }) {
  const electronApp = await electron.launch({
    args: buildLaunchArgs(userDataDir),
    cwd: APP_ROOT,
    env: buildLaunchEnv(dataDir, env)
  });
  try {
    await traceApp(electronApp);
    const window = await electronApp.firstWindow();
    electronAppByWindow.set(window, electronApp);
    if (waitForReady) {
      await waitForConnected(window);
    }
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

  fs.writeFileSync(imagePath, PNG_1X1);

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

function writeFileEnsuringDir(filePath, content) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, content);
}

/**
 * Choose `filePaths` in the app the way a user does: main's file dialog is
 * stubbed for one "Add Files" call, so the app approves exactly these paths
 * (main reads only files the user chose; see lib/ipc-guard.js). Use it before
 * window.loadImage(path) or any IPC call that takes paths.
 */
async function chooseFilesInApp(electronApp, window, filePaths) {
  await electronApp.evaluate(({ dialog }, paths) => {
    const showOpenDialog = dialog.showOpenDialog;
    dialog.showOpenDialog = async () => {
      dialog.showOpenDialog = showOpenDialog;
      return { canceled: false, filePaths: paths };
    };
  }, filePaths);
  const result = await window.evaluate(() => window.appAPI.selectImages());
  if (!result || !result.success) {
    throw new Error(`The app did not accept the chosen files: ${JSON.stringify(result)}`);
  }
}

// Paths a payload hands to main, which the user must have chosen first.
function payloadPaths(channel, payload) {
  if (channel === 'perform-ocr' && payload && payload.imagePath) {
    return [payload.imagePath];
  }
  if (channel === 'add-to-queue' && payload && Array.isArray(payload.filePaths)) {
    return payload.filePaths;
  }
  return [];
}

// Calls an appAPI method as the renderer would. Paths in the payload are
// chosen in the app first (chooseFilesInApp), as a user would have done.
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

  const paths = payloadPaths(channel, payload);
  if (paths.length > 0) {
    const electronApp = electronAppByWindow.get(window);
    if (!electronApp) {
      throw new Error('invokeIpc with paths needs a window opened by launchApp()');
    }
    await chooseFilesInApp(electronApp, window, paths);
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

function getDiscoveryFilePath(userDataDir) {
  return path.join(userDataDir, DISCOVERY_FILE_NAME);
}

// The backend's discovery record (url, port, token, instance, pid, ...).
function readDiscoveryFile(userDataDir) {
  return JSON.parse(fs.readFileSync(getDiscoveryFilePath(userDataDir), 'utf-8'));
}

function isProcessAlive(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return error.code === 'EPERM';
  }
}

// Raw HTTP from the test process, bypassing the app (and any proxy settings).
function httpGet(port, requestPath, headers = {}) {
  return new Promise((resolve, reject) => {
    const request = http.request(
      { host: '127.0.0.1', port, path: requestPath, method: 'GET', headers, agent: false },
      (response) => {
        const chunks = [];
        response.on('data', (chunk) => chunks.push(chunk));
        response.on('end', () => {
          resolve({
            status: response.statusCode,
            headers: response.headers,
            body: Buffer.concat(chunks).toString('utf-8')
          });
        });
      }
    );
    request.on('error', reject);
    request.setTimeout(5000, () => request.destroy(new Error(`GET ${requestPath} timed out`)));
    request.end();
  });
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

module.exports = {
  APP_ROOT,
  PNG_1X1,
  buildLaunchArgs,
  buildLaunchEnv,
  chooseFilesInApp,
  createFixtures,
  createIsolatedProfile,
  getDiscoveryFilePath,
  httpGet,
  invokeIpc,
  isProcessAlive,
  launchApp,
  readDiscoveryFile,
  removeDirQuietly,
  removeIsolatedProfile,
  runElectronUntilExit,
  waitForConnected,
  waitForStartupState,
  writeFileEnsuringDir
};
