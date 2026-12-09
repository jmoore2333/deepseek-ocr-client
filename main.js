const { app, BrowserWindow, Menu, ipcMain, dialog, net, shell, session, protocol, screen, clipboard } = require('electron');
const path = require('path');
const { spawn } = require('child_process');
const fs = require('fs');
const os = require('os');
const { pathToFileURL } = require('url');
const JSZip = require('jszip');
const {
  PYTHON_ENV_SETUP_MARKER,
  SESSION_DATA_DIR_NAME,
  getDataLayout,
  getMockModeIsolationError,
  migrateLegacyData,
  resolveDataRoot
} = require('./lib/data-root');
const {
  applyConfirmedCleanup,
  getDirectorySize,
  normalizeRetentionCriteria,
  prepareRetentionPolicyUpdate,
  previewRetentionCleanup,
  readRetentionPolicy,
  runStartupCleanup
} = require('./lib/retention');
const { classifyFolderEntries } = require('./lib/folder-inputs');
const {
  INPUT_EXTENSIONS,
  describeSupportedInputTypes,
  getInputDialogFilters,
  getInputMimeType
} = require('./lib/input-types');
const { findQueueItem, resolveQueueItemResult } = require('./lib/queue-item-results');
const { windowSizeFor } = require('./lib/window-size');
const { describeStartupFailure } = require('./ui/errors');
const {
  BIND_ERROR_EXIT_CODE,
  buildBackendEnv,
  createBackendClient,
  createBackendIdentity,
  createLineSplitter,
  createTextTail,
  describeExitStatus,
  describeStartupExit,
  evaluateHealth,
  pickFreePort,
  tailLines
} = require('./lib/backend-connection');
const {
  BACKEND_PROTOCOL_PRIVILEGES,
  BACKEND_PROTOCOL_SCHEME,
  resolveBackendProtocolPath
} = require('./lib/backend-protocol');
const {
  collectFileNames,
  createRedactor,
  sanitizeBackendDiagnostics
} = require('./lib/diagnostics-privacy');
const { cudaDevicePin, detectHardwareTarget } = require('./lib/gpu-target');
const { findTarget, getLockPath, listTargets, loadRuntimeManifest } = require('./lib/runtime-manifest');
const {
  estimateSetupNeeds,
  listAppModules,
  markRuntimeForRepair,
  runManagedSetup,
  sha256File,
  toSetupError
} = require('./lib/runtime-setup');
const { createProcessRunner } = require('./lib/setup-process');
const { hasProxyEnv, proxyUrlFromPacResult } = require('./lib/uv-env');
const {
  backendFailure,
  mergeQueueAddOutcomes,
  planUploadBatches,
  postFormData,
  skippedEntries
} = require('./lib/backend-requests');
const { createIpcGuard } = require('./lib/ipc-guard');
const {
  CONTENT_SECURITY_POLICY,
  classifyFileRequest,
  isDevToolsUrl,
  isPermissionAllowed,
  isTrustedExternalUrl,
  toSafeExternalUrl
} = require('./lib/window-security');
const { buildApplicationMenuTemplate } = require('./lib/app-menu');
const { formatBuildLabel, resolveBuildInfo } = require('./lib/build-info');

// For automated tests: DEEPSEEK_OCR_BACKGROUND_WINDOW=1 keeps the app out of
// the way of whoever uses the machine. The window is never shown or focused,
// and on macOS the app gets no Dock icon and never becomes the active app.
// Tests drive the page through the DevTools protocol, which needs neither.
const BACKGROUND_WINDOW = process.env.DEEPSEEK_OCR_BACKGROUND_WINDOW === '1';
if (BACKGROUND_WINDOW && process.platform === 'darwin') {
  app.setActivationPolicy('accessory');
}

let mainWindow;
const RETENTION_POLICY_FILE = 'retention-policy.json';
// Written into ./venv by start.py: which lock the development venv was installed from.
const DEV_VENV_STAMP_FILE = '.deepseek-ocr-runtime.json';

const MAIN_LOG_BUFFER_MAX = 1800;
const mainLogBuffer = [];

function formatLocalTimestamp(date = new Date()) {
  const pad = (value, size = 2) => String(value).padStart(size, '0');
  const year = date.getFullYear();
  const month = pad(date.getMonth() + 1);
  const day = pad(date.getDate());
  const hours = pad(date.getHours());
  const minutes = pad(date.getMinutes());
  const seconds = pad(date.getSeconds());
  const milliseconds = pad(date.getMilliseconds(), 3);
  const offsetMinutes = -date.getTimezoneOffset();
  const sign = offsetMinutes >= 0 ? '+' : '-';
  const absOffset = Math.abs(offsetMinutes);
  const offsetHours = pad(Math.floor(absOffset / 60));
  const offsetRemainder = pad(absOffset % 60);
  return `${year}-${month}-${day}T${hours}:${minutes}:${seconds}.${milliseconds}${sign}${offsetHours}:${offsetRemainder}`;
}

function getLocalTimezone() {
  try {
    return Intl.DateTimeFormat().resolvedOptions().timeZone || 'local';
  } catch (error) {
    return 'local';
  }
}

function getZipEntryLocalDate() {
  const now = new Date();
  return new Date(now.getTime() - (now.getTimezoneOffset() * 60 * 1000));
}

function appendMainLog(level, source, message) {
  const entry = {
    timestamp: formatLocalTimestamp(),
    level,
    source,
    message: String(message)
  };
  mainLogBuffer.push(entry);
  if (mainLogBuffer.length > MAIN_LOG_BUFFER_MAX) {
    mainLogBuffer.splice(0, mainLogBuffer.length - MAIN_LOG_BUFFER_MAX);
  }
}

function getMainLogTail(limit = 300) {
  return mainLogBuffer.slice(Math.max(0, mainLogBuffer.length - limit));
}

function logDataRoot(level, message) {
  const line = `[data-root] ${message}`;
  if (level === 'error') {
    console.error(line);
  } else if (level === 'warn') {
    console.warn(line);
  } else {
    console.log(line);
  }
  appendMainLog(level, 'data-root', message);
}

function focusMainWindow() {
  if (!mainWindow || mainWindow.isDestroyed()) {
    if (app.isReady()) {
      createWindow();
    }
    return;
  }
  if (BACKGROUND_WINDOW) {
    return;
  }
  if (mainWindow.isMinimized()) {
    mainWindow.restore();
  }
  mainWindow.show();
  if (process.platform === 'darwin') {
    app.focus({ steal: true });
  }
  mainWindow.focus();
}

// Dock click ('activate') and a second launch ('second-instance') both land
// here: show a window, and bring back a backend that stopped since.
function reopenMainWindow() {
  focusMainWindow();
  ensureBackendRunning();
}

/**
 * Process bootstrap. Runs at module load, before 'ready' and before anything
 * touches a session, in this order:
 *   1. refuse mock-backend (test) runs that are not isolated from the real
 *      profile, before the lock touches or signals that profile;
 *   2. move Chromium's session data to <userData>/electron-session, also in a
 *      second instance that is about to quit: Chromium 120 deletes every
 *      sibling of Cache/Cache_Data when it creates the network context, and
 *      <userData>/cache (= Cache on case-insensitive file systems) used to hold
 *      the model and all OCR outputs;
 *   3. single-instance lock, so a second instance never moves data or
 *      rebuilds Python under a running first instance;
 *   4. resolve the data root and migrate legacy data into it.
 * Returns the data root, or null when this process must not continue.
 */
function bootstrapProcess() {
  const userDataPath = app.getPath('userData');
  const resolvedDataRoot = resolveDataRoot({ userDataPath });

  const isolationError = getMockModeIsolationError({
    env: process.env,
    hasUserDataDirSwitch: app.commandLine.hasSwitch('user-data-dir'),
    userDataPath,
    dataRoot: resolvedDataRoot
  });
  if (isolationError) {
    console.error(`[startup] ${isolationError}`);
    app.exit(1);
    return null;
  }

  app.setPath('sessionData', path.join(userDataPath, SESSION_DATA_DIR_NAME));

  if (!app.requestSingleInstanceLock()) {
    app.quit();
    return null;
  }
  app.on('second-instance', reopenMainWindow);

  try {
    migrateLegacyData({ userDataPath, dataRoot: resolvedDataRoot, log: logDataRoot });
  } catch (error) {
    logDataRoot('error', `Data root migration failed: ${error.message}`);
  }
  return resolvedDataRoot;
}

const dataRoot = bootstrapProcess();
if (!dataRoot) {
  // Not isolated, or another instance owns this profile: register nothing else.
  return;
}

// Must happen before 'ready'; the handler is installed in configureDefaultSession().
protocol.registerSchemesAsPrivileged([
  { scheme: BACKEND_PROTOCOL_SCHEME, privileges: { ...BACKEND_PROTOCOL_PRIVILEGES } }
]);

const DISCOVERY_FILE_NAME = 'backend.json';
const BACKEND_READY_POLL_MS = 300;
const BACKEND_HEALTH_TIMEOUT_MS = 2000;
const BACKEND_SLOW_START_NOTICE_MS = 60 * 1000;
const BACKEND_READY_TIMEOUT_MS = 10 * 60 * 1000;
const BACKEND_STOP_TIMEOUT_MS = 5000;
// After 'exit', how long to wait for the pipes to drain before reading the stderr tail.
const BACKEND_OUTPUT_DRAIN_MS = 1000;
const BACKEND_PROTOCOL_TIMEOUT_MS = 30 * 1000;
const NULL_BODY_STATUSES = new Set([101, 204, 205, 304]);

// Command, arguments and environment of the backend, prepared once per app
// run (Python setup included); restarts reuse it without setup or retention.
let backendLaunchSpec = null;
// The current backend process with its per-launch port, token, instance and client.
let backendRun = null;
// In-flight start or restart, shared by every caller.
let backendStartPromise = null;
let backendState = { state: 'starting', message: 'Starting OCR backend...', code: null, hint: '', stderrTail: '' };
let isQuitting = false;
// Base names of documents sent to the backend this session, hashed in diagnostics.
const sessionDocumentNames = new Set();

let startupStatus = {
  phase: 'booting',
  message: 'Starting application...',
  progress: 0,
  state: 'running',
  updatedAt: Date.now()
};

function emitStartupStatus() {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send('startup-status', startupStatus);
  }
}

function setStartupStatus(phase, message, progress, state = 'running') {
  startupStatus = {
    phase,
    message,
    progress,
    state,
    updatedAt: Date.now()
  };
  console.log(`[startup] ${phase} ${progress}% ${message}`);
  appendMainLog('info', 'startup', `${phase} ${progress}% ${message}`);
  emitStartupStatus();
}

function emitBackendState() {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send('backend-state', backendState);
  }
}

// state: 'starting' | 'ready' | 'exited' | 'restarting' | 'error'. A failed
// setup adds its error code and the hint on what to do (also part of message).
function setBackendState(state, { message = '', code = null, hint = '', stderrTail = '' } = {}) {
  backendState = { state, message, code, hint, stderrTail };
  const level = state === 'error' || state === 'exited' ? 'warn' : 'info';
  appendMainLog(level, 'backend', `State ${state}${message ? `: ${message}` : ''}`);
  emitBackendState();
}

function getVenvPythonPath(venvDir) {
  if (process.platform === 'win32') {
    return path.join(venvDir, 'Scripts', 'python.exe');
  }
  return path.join(venvDir, 'bin', 'python');
}

function getAppPaths() {
  const runtimeRoot = app.isPackaged ? process.resourcesPath : __dirname;
  const { pythonEnvRoot, modelCacheDir, outputsDir } = getDataLayout(dataRoot);

  const venvDir = path.join(pythonEnvRoot, 'venv');

  return {
    runtimeRoot,
    backendScript: path.join(runtimeRoot, 'backend', 'ocr_server.py'),
    mockBackendScript: path.join(runtimeRoot, 'tests', 'e2e', 'mock_backend.js'),
    uvBinary: path.join(runtimeRoot, 'runtime', process.platform === 'win32' ? 'uv.exe' : 'uv'),
    requirementsDir: path.join(runtimeRoot, 'requirements'),
    dataRoot,
    pythonEnvRoot,
    // Where 2.0.x kept the runtime; removed after a successful setup if the
    // data-root migration could not move it.
    legacyPythonEnvRoot: path.join(app.getPath('userData'), 'python_env'),
    pythonInstallDir: path.join(pythonEnvRoot, 'python'),
    venvDir,
    venvPython: getVenvPythonPath(venvDir),
    setupMarkerPath: path.join(pythonEnvRoot, PYTHON_ENV_SETUP_MARKER),
    uvCacheDir: path.join(pythonEnvRoot, 'uv-cache'),
    pipCacheDir: path.join(pythonEnvRoot, 'pip-cache'),
    modelCacheDir,
    outputsDir
  };
}

function ensureDirectory(dirPath) {
  fs.mkdirSync(dirPath, { recursive: true });
}

function readJsonFile(filePath) {
  if (!fs.existsSync(filePath)) {
    return null;
  }
  try {
    return JSON.parse(fs.readFileSync(filePath, 'utf-8'));
  } catch (error) {
    return null;
  }
}

function writeJsonFile(filePath, value) {
  ensureDirectory(path.dirname(filePath));
  fs.writeFileSync(filePath, JSON.stringify(value, null, 2), 'utf-8');
}

// { version, gitCommit, gitDirty } of this app, for the diagnostics export and the
// About panel. A packaged build reads the build-info.json written at build time,
// once. A development run asks git each time, so the answer follows new commits.
let packagedBuildInfoPromise = null;
function getBuildInfo() {
  if (app.isPackaged && packagedBuildInfoPromise) {
    return packagedBuildInfoPromise;
  }
  const promise = resolveBuildInfo({
    isPackaged: app.isPackaged,
    version: app.getVersion(),
    resourcesPath: process.resourcesPath,
    packageJson: app.isPackaged ? readJsonFile(path.join(app.getAppPath(), 'package.json')) : null,
    appDir: app.getAppPath()
  });
  if (app.isPackaged) {
    packagedBuildInfoPromise = promise;
  }
  return promise;
}

// macOS shows "Version 2.1.0 (1a2b3c4)" in About; the commit gets "-dirty" when
// the build had uncommitted changes. Without a known commit the default stays.
async function setAboutPanelBuildInfo() {
  const info = await getBuildInfo();
  const label = formatBuildLabel(info);
  if (label) {
    app.setAboutPanelOptions({ applicationVersion: info.version, version: label });
  }
}

function statDiskFreeBytes(targetPath) {
  try {
    const statfs = fs.statfsSync(targetPath);
    return Number(statfs.bavail) * Number(statfs.bsize);
  } catch (error) {
    return null;
  }
}

function getRetentionPolicyPath() {
  return path.join(app.getPath('userData'), RETENTION_POLICY_FILE);
}

// What the last startup cleanup removed this session (shown in the UI), or null.
let lastStartupCleanupReport = null;

// The effective policy (cleanupOnStartup only when confirmed for its limits
// and this data folder's outputs) and whether a stored startup cleanup still
// waits for that confirmation.
function loadRetentionPolicyState() {
  return readRetentionPolicy(readJsonFile(getRetentionPolicyPath()), { outputsDir: getAppPaths().outputsDir });
}

function loadRetentionPolicy() {
  return loadRetentionPolicyState().policy;
}

// request: {outputRetentionDays, maxQueueRuns, cleanupOnStartup, confirmStartupCleanup}
function saveRetentionPolicy(request) {
  const update = prepareRetentionPolicyUpdate(readJsonFile(getRetentionPolicyPath()), request, {
    outputsDir: getAppPaths().outputsDir
  });
  if (!update.ok) {
    const error = new Error(update.error);
    error.code = update.errorCode;
    throw error;
  }
  writeJsonFile(getRetentionPolicyPath(), update.policy);
  appendMainLog('info', 'retention', `Saved retention policy: ${JSON.stringify(update.policy)}`);
  return update.policy;
}

// Limits from the request, or the saved policy's where the request has none.
function resolveRetentionCriteria(request) {
  return normalizeRetentionCriteria(request, loadRetentionPolicy());
}

// Deletes only the confirmed run ids that still match the criteria.
function runRetentionCleanup(paths, criteria, runIds) {
  const report = {
    ...applyConfirmedCleanup(paths.outputsDir, criteria, runIds),
    scannedAt: formatLocalTimestamp()
  };
  appendMainLog('info', 'retention', `Retention cleanup: ${JSON.stringify(report)}`);
  return report;
}

// Chromium's HTTP cache keeps every page image and /progress body the window
// fetched from the backend; retention never covered it. Returns true on success.
async function clearChromiumHttpCache(reason) {
  try {
    await session.defaultSession.clearCache();
    appendMainLog('info', 'retention', `Cleared Chromium HTTP cache (${reason})`);
    return true;
  } catch (error) {
    appendMainLog('warn', 'retention', `Could not clear Chromium HTTP cache (${reason}): ${error.message}`);
    return false;
  }
}

// Managed runtime state: requirements/runtime.json, the hardware decision of
// this launch, and the child-process runner of a setup in progress.
let runtimeManifest = null;
let hardwareDecisionPromise = null;
let lastHardwareDecision = null;
let activeSetupRunner = null;

// Managed Python runtime. First-run setup itself lives in lib/runtime-setup.js
// (with lib/gpu-target.js, lib/uv-env.js, lib/python-env.js, ...); this part
// connects it to the app: paths, hardware detection once per launch, startup
// status, Cancel, the preflight report and the development runtime.

function isManagedRuntime() {
  return app.isPackaged || process.env.DEEPSEEK_OCR_MANAGED_RUNTIME === '1';
}

function getRuntimeManifest(paths) {
  if (!runtimeManifest) {
    try {
      runtimeManifest = loadRuntimeManifest(paths.requirementsDir);
    } catch (error) {
      const manifestError = new Error(`${error.message}. Reinstall DeepSeek OCR.`);
      manifestError.code = 'runtime_invalid';
      manifestError.stage = 'setup';
      throw manifestError;
    }
  }
  return runtimeManifest;
}

function logSetup(level, message) {
  const line = `[setup] ${message}`;
  if (level === 'error') {
    console.error(line);
  } else if (level === 'warn') {
    console.warn(line);
  } else {
    console.log(line);
  }
  appendMainLog(level === 'debug' ? 'info' : level, 'setup', message);
}

function describeHardwareDecision(decision) {
  if (decision.status === 'supported') {
    return `Hardware: ${decision.displayName} -> runtime target ${decision.target.id}`;
  }
  return `Hardware (${decision.status}${decision.reason ? `, ${decision.reason}` : ''}): ${decision.message}`;
}

/**
 * Which runtime this machine needs (lib/gpu-target.js), decided once per
 * launch without blocking the main thread. A GPU query that failed or timed
 * out is not cached, so Retry asks again.
 */
async function detectHardware(paths) {
  if (!hardwareDecisionPromise) {
    const manifest = getRuntimeManifest(paths);
    hardwareDecisionPromise = detectHardwareTarget({
      platform: process.platform,
      arch: process.arch,
      osRelease: os.release(),
      runningUnderTranslation: Boolean(app.runningUnderARM64Translation),
      manifest
    }).then((decision) => {
      lastHardwareDecision = decision;
      if (decision.status === 'unknown') {
        hardwareDecisionPromise = null;
      }
      logSetup(decision.status === 'supported' ? 'info' : 'warn', describeHardwareDecision(decision));
      return decision;
    }, (error) => {
      hardwareDecisionPromise = null;
      throw error;
    });
  }
  return hardwareDecisionPromise;
}

/**
 * The proxy the OS (or a PAC script) configures for `url`, as a proxy URL for
 * child processes, or null. Apps started from the Finder, Dock or Start menu
 * do not see a shell's HTTPS_PROXY, but Chromium resolves the system settings.
 */
async function resolveSystemProxyUrl(url) {
  try {
    const rules = await Promise.race([
      session.defaultSession.resolveProxy(url),
      delay(5000).then(() => 'DIRECT')
    ]);
    const proxyUrl = proxyUrlFromPacResult(rules);
    if (proxyUrl) {
      logSetup('info', `Using the system proxy ${proxyUrl} for ${new URL(url).host}`);
    }
    return proxyUrl;
  } catch (error) {
    return null;
  }
}

function buildPreflightReport(paths, hardware = lastHardwareDecision) {
  let manifest = null;
  try {
    manifest = getRuntimeManifest(paths);
  } catch (error) {
    manifest = null;
  }
  const managedRuntime = isManagedRuntime();
  const setupMarker = readJsonFile(paths.setupMarkerPath);
  const platformTarget = { platform: process.platform, arch: process.arch };
  let target = null;
  if (manifest) {
    if (hardware && hardware.status === 'supported') {
      target = hardware.target;
    } else if (!hardware || hardware.status === 'unknown') {
      target = (setupMarker && findTarget(manifest, { ...platformTarget, id: setupMarker.gpu_target })) ||
        listTargets(manifest, platformTarget)[0] || null;
    }
  }
  let lockHash = null;
  try {
    lockHash = target ? sha256File(getLockPath(paths.requirementsDir, target)) : null;
  } catch (error) {
    lockHash = null;
  }
  const setupComplete = Boolean(
    setupMarker && setupMarker.status === 'complete' && target &&
    setupMarker.gpu_target === target.id && setupMarker.lock_hash === lockHash &&
    fs.existsSync(paths.venvPython)
  );
  const pythonEnvBytes = getDirectorySize(paths.pythonEnvRoot);
  const modelCacheBytes = getDirectorySize(paths.modelCacheDir);
  const modelLikelyPresent = modelCacheBytes > (800 * 1024 * 1024);
  const freeBytes = statDiskFreeBytes(paths.dataRoot);
  const needs = manifest && target
    ? estimateSetupNeeds({ manifest, target, setupDone: setupComplete || !managedRuntime, modelPresent: modelLikelyPresent })
    : null;
  const expectedDownloadBytes = needs ? needs.downloadBytes : 0;
  const expectedRequiredBytes = needs ? needs.requiredBytes : 0;
  const diskOk = freeBytes === null || !needs ? null : freeBytes >= expectedRequiredBytes;

  const estimateMinutesAtMbps = (mbps) => {
    if (expectedDownloadBytes <= 0 || mbps <= 0) {
      return 0;
    }
    const bits = expectedDownloadBytes * 8;
    const seconds = bits / (mbps * 1_000_000);
    return Math.round(seconds / 60);
  };

  return {
    checkedAt: formatLocalTimestamp(),
    runtimeMode: managedRuntime ? 'managed' : 'development',
    platformSupported: hardware ? hardware.status !== 'unsupported' : null,
    hardware: hardware
      ? {
        status: hardware.status,
        reason: hardware.reason || null,
        message: hardware.status === 'supported' ? hardware.displayName : hardware.message,
        gpu: hardware.gpu || null
      }
      : null,
    runtimeTarget: target ? target.id : null,
    setupComplete,
    modelCachePresent: modelLikelyPresent,
    pythonEnvBytes,
    modelCacheBytes,
    expectedDownloadBytes,
    expectedRequiredBytes,
    freeDiskBytes: freeBytes,
    diskOk,
    estimatedMinutes: {
      fast_100mbps: estimateMinutesAtMbps(100),
      typical_30mbps: estimateMinutesAtMbps(30),
      slow_10mbps: estimateMinutesAtMbps(10)
    }
  };
}

/**
 * Packaged builds (and dev runs with DEEPSEEK_OCR_MANAGED_RUNTIME=1): set up
 * or verify the managed runtime under <dataRoot>/python_env. Resolves
 * runManagedSetup()'s result; errors carry .stage 'setup', .code and .hint.
 */
async function setupPythonEnvironmentWithUv(paths) {
  const runner = createProcessRunner();
  activeSetupRunner = runner;
  try {
    const manifest = getRuntimeManifest(paths);
    setStartupStatus('setup-detect-hardware', 'Checking this computer...', 9);
    const hardware = await detectHardware(paths);
    runner.throwIfCancelled();
    const systemProxyUrl = hasProxyEnv(process.env) ? null : await resolveSystemProxyUrl('https://pypi.org/simple/');
    return await runManagedSetup({
      paths,
      manifest,
      hardware,
      runner,
      platform: process.platform,
      arch: process.arch,
      appVersion: app.getVersion(),
      baseEnv: process.env,
      systemProxyUrl,
      onStatus: (phase, message, progress) => setStartupStatus(phase, message, progress),
      log: logSetup
    });
  } catch (error) {
    throw toSetupError(error, 'Setup');
  } finally {
    if (activeSetupRunner === runner) {
      activeSetupRunner = null;
    }
  }
}

/** Stop a running first-run setup (Cancel, or quit). Returns true if one was running. */
function cancelSetup() {
  const runner = activeSetupRunner;
  if (!runner) {
    return false;
  }
  logSetup('warn', 'Cancelling setup');
  runner.cancel();
  return true;
}

/**
 * Development runs use ./venv (built by start.py from the same locks) or the
 * system Python. Nothing is created under the data root's python_env, and
 * unsupported hardware is only logged, so contributors can still work on the
 * UI on any machine.
 */
async function prepareDevelopmentRuntime(paths) {
  setStartupStatus('dev-env', 'Using the development Python environment', 20);
  const venvDir = path.join(__dirname, 'venv');
  const venvPython = process.platform === 'win32'
    ? path.join(venvDir, 'Scripts', 'python.exe')
    : path.join(venvDir, 'bin', 'python3');
  const hasVenv = fs.existsSync(venvPython);
  const pythonExecutable = hasVenv ? venvPython : (process.platform === 'win32' ? 'python' : 'python3');

  let hardware = null;
  try {
    hardware = await detectHardware(paths);
  } catch (error) {
    logSetup('warn', `Hardware detection failed: ${error.message}`);
  }
  const target = hardware && hardware.status === 'supported' ? hardware.target : null;
  if (!hasVenv) {
    logSetup('warn', 'No ./venv found; using the system Python. Run `python start.py` to build ./venv from the locked dependencies.');
  } else if (target) {
    const stamp = readJsonFile(path.join(venvDir, DEV_VENV_STAMP_FILE));
    let lockHash = null;
    try {
      lockHash = sha256File(getLockPath(paths.requirementsDir, target));
    } catch (error) {
      lockHash = null;
    }
    if (!stamp || stamp.lock_hash !== lockHash || stamp.gpu_target !== target.id) {
      logSetup('warn', `./venv is not installed from the current ${target.lock}. Run \`python start.py\` to update it.`);
    }
  }
  return {
    pythonExecutable,
    gpuTarget: target ? target.id : null,
    cudaVisibleDevices: target && target.runtime_backend === 'torch' ? cudaDevicePin({ hardware, env: process.env }) : null
  };
}

// Setup failures carry a string code ('unsupported_hardware', ...); a backend
// that exited during startup carries its exit code.
function getStartupErrorCode(error) {
  if (error.stage === 'setup' && typeof error.code === 'string') {
    return error.code;
  }
  return error.exitCode ?? null;
}

function getStartupErrorMessage(error) {
  return error.hint ? `${error.message} ${error.hint}` : error.message;
}

/**
 * The backend could not import its packages from a managed runtime that setup
 * had completed (files removed by antivirus or by hand): make Retry rebuild
 * the runtime from the uv cache instead of relaunching it unchanged. Not for
 * the app's own modules, and only once per lock (lib/runtime-setup.js), so a
 * failure a rebuild cannot fix never turns Retry into a rebuild loop.
 */
function noteRuntimeImportFailure(error) {
  if (error.kind !== 'import' || !backendLaunchSpec || !backendLaunchSpec.managedRuntime) {
    return;
  }
  const paths = getAppPaths();
  try {
    const result = markRuntimeForRepair(paths.setupMarkerPath, {
      importText: `${error.stderrTail || ''}\n${error.message}`,
      appModules: listAppModules(path.dirname(paths.backendScript))
    });
    if (result.marked) {
      backendLaunchSpec = null;
      error.hint = 'Choose Restart OCR engine to repair the Python runtime.';
      logSetup('warn', 'The OCR backend could not load its Python packages; Restart OCR engine repairs the Python runtime.');
    } else if (result.reason === 'already_repaired') {
      error.hint = 'The Python runtime was already rebuilt once for this version and the problem remains. ' +
        'Export diagnostics and report an issue. To rebuild it anyway, quit DeepSeek OCR, delete the folder ' +
        `${paths.venvDir} and start the app again (the downloaded packages are reused).`;
      logSetup('warn', 'The OCR backend still cannot load its Python packages after a repair; not rebuilding again.');
    } else if (result.reason === 'app_code') {
      error.hint = `This is a problem in DeepSeek OCR itself (module ${result.module}), not in its Python runtime. ` +
        'Export diagnostics and report an issue.';
    }
  } catch (markError) {
    logSetup('warn', `Could not mark the Python runtime for repair: ${markError.message}`);
  }
}

// The primary display's work area, or null before the screen module is ready.
function getPrimaryWorkArea() {
  try {
    return screen.getPrimaryDisplay().workAreaSize;
  } catch (error) {
    return null;
  }
}

function createWindow() {
  mainWindow = new BrowserWindow({
    // 1440x900, at least 1024x700; both fit the screen (lib/window-size.js).
    ...windowSizeFor(getPrimaryWorkArea()),
    show: !BACKGROUND_WINDOW,
    webPreferences: {
      // A window that is never shown still runs its timers at full speed.
      ...(BACKGROUND_WINDOW ? { backgroundThrottling: false } : {}),
      preload: path.join(__dirname, 'preload.js'),
      // No Node in the renderer, an isolated preload world and Chromium's
      // OS-level sandbox; the preload needs nothing but 'electron'.
      sandbox: true,
      contextIsolation: true,
      nodeIntegration: false,
      nodeIntegrationInSubFrames: false,
      nodeIntegrationInWorker: false,
      webSecurity: true,
      allowRunningInsecureContent: false,
      webviewTag: false,
      navigateOnDragDrop: false,
      // The only text field takes page numbers; on Linux the checker would
      // also download dictionaries from Google.
      spellcheck: false,
      devTools: !app.isPackaged,
      safeDialogs: true
    },
    icon: path.join(__dirname, 'assets', 'icon.png')
  });

  // Navigation and new windows are locked for every web contents in
  // 'web-contents-created' (lockNavigation), this window included.
  mainWindow.loadFile('index.html');
  mainWindow.webContents.on('did-finish-load', () => {
    emitStartupStatus();
    emitBackendState();
  });
  confirmCloseWhileBusy(mainWindow);

  // Open DevTools in development mode
  if (process.argv.includes('--dev')) {
    mainWindow.webContents.openDevTools();
  }

  mainWindow.on('closed', function () {
    mainWindow = null;
    // A new window is a new renderer: it gets only what it is given again.
    ipcGuard.reset();
  });
}

/**
 * The app never navigates: its single document is index.html, loaded by
 * main. Links, form posts, meta refreshes, dropped files, redirects and
 * frame navigations are stopped in every web contents, new windows and
 * <webview>s are denied. Links reach the browser only through
 * openExternalSafe() (the 'open-external' IPC channel).
 */
function lockNavigation(contents) {
  const blockNavigation = (event) => {
    if (event.isSameDocument || isDevToolsUrl(event.url)) {
      return;
    }
    event.preventDefault();
    let scheme = 'invalid URL';
    try {
      scheme = new URL(event.url).protocol;
    } catch (error) {
      // Logged as an invalid URL.
    }
    appendMainLog('warn', 'navigation', `Blocked a ${event.isMainFrame === false ? 'frame' : 'page'} navigation (${scheme})`);
  };
  contents.on('will-navigate', blockNavigation);
  contents.on('will-frame-navigate', blockNavigation);
  contents.on('will-redirect', blockNavigation);
  contents.setWindowOpenHandler(() => ({ action: 'deny' }));
  contents.on('will-attach-webview', (event) => event.preventDefault());
}

/**
 * The one way a URL leaves the app. Only https links without a user name or
 * password are opened; a link to any site but the project's own asks first
 * and shows the full address. Resolves 'opened', 'refused' or 'canceled'.
 */
async function openExternalSafe(rawUrl) {
  const url = toSafeExternalUrl(rawUrl);
  if (!url) {
    appendMainLog('warn', 'navigation', 'Refused to open a link that is not a plain https URL');
    return 'refused';
  }
  if (!isTrustedExternalUrl(url)) {
    const options = {
      type: 'question',
      title: 'Open Link',
      message: 'Open this link in your web browser?',
      detail: url,
      buttons: ['Open Link', 'Cancel'],
      defaultId: 0,
      cancelId: 1,
      noLink: true
    };
    const parent = mainWindow && !mainWindow.isDestroyed() ? mainWindow : null;
    const { response } = parent ? await dialog.showMessageBox(parent, options) : await dialog.showMessageBox(options);
    if (response !== 0) {
      return 'canceled';
    }
  }
  await shell.openExternal(url);
  return 'opened';
}

function protocolResponse(status, body = null, contentType = 'text/plain; charset=utf-8') {
  const headers = { 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' };
  if (contentType) {
    headers['Content-Type'] = contentType;
  }
  return new Response(NULL_BODY_STATUSES.has(status) ? null : body, { status, headers });
}

// ocr-backend://local/... -> GET <backend><path> with the API token.
async function handleBackendProtocolRequest(request) {
  const backendPath = request.method === 'GET' ? resolveBackendProtocolPath(request.url) : null;
  if (!backendPath) {
    return protocolResponse(404, 'Not found');
  }
  const client = getReadyBackendClient();
  if (!client) {
    return protocolResponse(503, 'The OCR backend is not running');
  }
  try {
    const response = await client.get(backendPath, {
      responseType: 'arraybuffer',
      timeout: BACKEND_PROTOCOL_TIMEOUT_MS,
      validateStatus: () => true
    });
    return protocolResponse(response.status, Buffer.from(response.data), response.headers['content-type'] || null);
  } catch (error) {
    return protocolResponse(502, 'The OCR backend did not answer');
  }
}

/**
 * Every file: request of every page. Served: the app's own UI files
 * (index.html, renderer.js, styles.css, assets/, ui/, vendor/) and local
 * files the user chose in the app (plus the backend's queue page previews).
 * Anything else, e.g. a script from another folder or a file:// UNC share,
 * gets 404, because in a file: page the CSP's 'self' matches every file: URL.
 * The Content-Security-Policy is set on these responses (as a header, not an
 * HTML meta tag, which Windows Defender heuristics flagged).
 */
async function handleFileProtocolRequest(request) {
  const target = request.method === 'GET' ? classifyFileRequest(request.url, __dirname) : null;
  if (!target || (target.kind !== 'app' && !ipcGuard.approvedPaths.isViewable(target.filePath))) {
    return protocolResponse(404, 'Not found');
  }
  let response;
  try {
    response = await net.fetch(pathToFileURL(target.filePath).href, { bypassCustomProtocolHandlers: true });
  } catch (error) {
    return protocolResponse(404, 'Not found');
  }
  const headers = new Headers(response.headers);
  headers.set('Content-Security-Policy', CONTENT_SECURITY_POLICY);
  headers.set('X-Content-Type-Options', 'nosniff');
  return new Response(response.body, { status: response.status, headers });
}

// One-time setup of the default session, before the first window loads.
function configureDefaultSession() {
  const defaultSession = session.defaultSession;
  defaultSession.setSpellCheckerEnabled(false);
  // Web content gets no permission except clipboard writes (the Copy
  // buttons) from the app document: no camera, microphone, geolocation,
  // notifications, clipboard reads, external protocol launches or devices.
  defaultSession.setPermissionRequestHandler((webContents, permission, callback, details) => {
    callback(isPermissionAllowed({ permission, requestingUrl: details && details.requestingUrl, appRoot: __dirname }));
  });
  defaultSession.setPermissionCheckHandler((webContents, permission, requestingOrigin, details) => {
    const requestingUrl = (details && details.requestingUrl) || (webContents ? webContents.getURL() : '');
    return isPermissionAllowed({ permission, requestingUrl, appRoot: __dirname });
  });
  defaultSession.setDevicePermissionHandler(() => false);
  protocol.handle('file', handleFileProtocolRequest);
  protocol.handle(BACKEND_PROTOCOL_SCHEME, handleBackendProtocolRequest);
}

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// Resolves true when `promise` settles within `ms`, false otherwise.
function settlesWithin(promise, ms) {
  let timer;
  return Promise.race([
    promise.then(() => true, () => true),
    new Promise((resolve) => {
      timer = setTimeout(() => resolve(false), ms);
    })
  ]).finally(() => clearTimeout(timer));
}

function backendStartError(kind, message, { exitCode = null, stderrTail = '' } = {}) {
  const error = new Error(message);
  error.kind = kind;
  error.exitCode = exitCode;
  error.stderrTail = stderrTail;
  return error;
}

function getDiscoveryFilePath() {
  return path.join(app.getPath('userData'), DISCOVERY_FILE_NAME);
}

// Remove backend.json unless a newer backend instance has replaced it.
function removeDiscoveryFile(instance) {
  const filePath = getDiscoveryFilePath();
  const record = readJsonFile(filePath);
  if (!record || record.instance !== instance) {
    return;
  }
  try {
    fs.rmSync(filePath, { force: true });
  } catch (error) {
    appendMainLog('warn', 'backend', `Could not remove ${DISCOVERY_FILE_NAME}: ${error.message}`);
  }
}

function getReadyBackendClient() {
  const run = backendRun;
  return run && run.ready && !run.exited ? run.client : null;
}

// The shared client of the running backend; throws while none is ready.
function getBackendClient() {
  const client = getReadyBackendClient();
  if (!client) {
    throw new Error('The OCR backend is not running.');
  }
  return client;
}

// Startup cleanup runs only for a policy the user confirmed for its current
// limits in this version's UI; a 2.0.x policy never deletes anything here.
function runStartupRetention(paths) {
  try {
    const stored = readJsonFile(getRetentionPolicyPath());
    const { policy, startupCleanupNeedsConfirmation } = readRetentionPolicy(stored, { outputsDir: paths.outputsDir });
    if (startupCleanupNeedsConfirmation) {
      appendMainLog('info', 'retention', 'Startup cleanup is off until it is confirmed again in the app (saved by an older version, changed elsewhere, or confirmed for another results folder).');
      return;
    }
    if (!policy.cleanupOnStartup) {
      return;
    }
    setStartupStatus('cleanup', 'Applying the confirmed results retention policy...', 8);
    const result = runStartupCleanup(paths.outputsDir, stored);
    if (result.ran) {
      lastStartupCleanupReport = { ...result.report, scannedAt: formatLocalTimestamp() };
      appendMainLog('info', 'retention', `Startup cleanup: ${JSON.stringify(lastStartupCleanupReport)}`);
      console.log(`[cleanup] Removed ${result.report.removedQueueRuns} runs`);
    }
  } catch (error) {
    appendMainLog('warn', 'retention', `Retention cleanup failed: ${error.message}`);
  }
}

// Command, arguments and launch-specific environment of the backend. Packaged
// builds set up (or verify) the managed Python environment here.
async function prepareBackendLaunch(paths) {
  if (process.env.DEEPSEEK_MOCK_BACKEND === '1') {
    if (!fs.existsSync(paths.mockBackendScript)) {
      throw new Error(`Mock backend script not found: ${paths.mockBackendScript}`);
    }
    return {
      command: process.execPath,
      args: [paths.mockBackendScript],
      // process.execPath is Electron in the main process; force Node-mode execution for mock backend scripts.
      env: { ELECTRON_RUN_AS_NODE: '1' },
      label: 'MockBackend',
      isMock: true
    };
  }

  // Check if backend script exists
  if (!fs.existsSync(paths.backendScript)) {
    throw new Error(`Python script not found: ${paths.backendScript}`);
  }

  let pythonExecutable;
  let gpuTarget = null;
  let cudaVisibleDevices = null;
  const managedRuntime = isManagedRuntime();
  if (managedRuntime) {
    let setup;
    try {
      setup = await setupPythonEnvironmentWithUv(paths);
    } catch (error) {
      error.stage = 'setup';
      throw error;
    }
    pythonExecutable = setup.pythonExecutable;
    gpuTarget = setup.target.id;
    cudaVisibleDevices = setup.cudaVisibleDevices || null;
  } else {
    ({ pythonExecutable, gpuTarget, cudaVisibleDevices } = await prepareDevelopmentRuntime(paths));
  }

  console.log(`Using Python: ${pythonExecutable}`);
  ensureDirectory(paths.dataRoot);
  ensureDirectory(paths.modelCacheDir);
  // The model download goes through the OS proxy when no proxy variable is set.
  const proxyUrl = hasProxyEnv(process.env) ? null : await resolveSystemProxyUrl('https://huggingface.co/');

  const linuxCudaAllocatorEnv = process.platform === 'linux'
    ? { PYTORCH_CUDA_ALLOC_CONF: process.env.PYTORCH_CUDA_ALLOC_CONF || 'expandable_segments:True' }
    : {};
  return {
    command: pythonExecutable,
    args: [paths.backendScript],
    env: {
      ...linuxCudaAllocatorEnv,
      ...(proxyUrl ? { HTTPS_PROXY: proxyUrl, HTTP_PROXY: proxyUrl } : {}),
      // The managed runtime must not pick up packages from the user's Python
      // set-up (CPython ignores these variables when they are empty).
      ...(managedRuntime ? { PYTHONPATH: '', PYTHONHOME: '', PYTHONSTARTUP: '' } : {}),
      PYTHONUNBUFFERED: '1',
      ...(gpuTarget ? { DEEPSEEK_OCR_GPU_TARGET: gpuTarget } : {}),
      // Several NVIDIA GPUs: the one the runtime was chosen (and verified) for.
      ...(cudaVisibleDevices ? { CUDA_VISIBLE_DEVICES: cudaVisibleDevices } : {})
    },
    label: 'Python',
    isMock: false,
    managedRuntime
  };
}

// Spawn one backend process with a fresh port, token and instance id.
async function spawnBackendProcess(spec, paths) {
  const port = await pickFreePort();
  const { token, instance } = createBackendIdentity();
  const env = buildBackendEnv({
    baseEnv: process.env,
    launchEnv: spec.env,
    port,
    token,
    instance,
    dataRoot: paths.dataRoot,
    modelCacheDir: paths.modelCacheDir,
    discoveryFile: getDiscoveryFilePath(),
    appVersion: app.getVersion(),
    mock: spec.isMock
  });
  // The token is passed in the environment only, never on the command line.
  const child = spawn(spec.command, spec.args, { windowsHide: true, env });
  const run = {
    child,
    port,
    token,
    instance,
    client: createBackendClient({ port, token }),
    ready: false,
    exited: false,
    stopRequested: false,
    exitInfo: null,
    stderrTail: createTextTail()
  };

  child.stdout.setEncoding('utf8');
  child.stderr.setEncoding('utf8');
  // The backend logs through Python logging on stderr. Its stdout carries what
  // the model code prints, i.e. the document text as it streams, so it never
  // enters the log buffer (and with it the diagnostics bundle); development
  // runs only echo it to the console.
  const stdoutLines = createLineSplitter((line) => {
    if (!app.isPackaged) {
      console.log(`${spec.label} (stdout): ${line}`);
    }
  });
  child.stdout.on('data', (text) => stdoutLines.push(text));
  child.stdout.on('end', () => stdoutLines.flush());
  const stderrLines = createLineSplitter((line) => {
    console.log(`${spec.label}: ${line}`);
    appendMainLog('warn', spec.label, line);
  });
  child.stderr.on('data', (text) => {
    run.stderrTail.append(text);
    stderrLines.push(text);
  });
  child.stderr.on('end', () => stderrLines.flush());

  run.exitPromise = new Promise((resolve) => {
    child.on('error', (error) => {
      appendMainLog('warn', 'backend', `Backend process error: ${error.message}`);
      // Only a failed spawn leaves no process behind (and maybe no 'exit' event).
      if (child.pid === undefined && !run.exited) {
        run.exited = true;
        run.exitInfo = { code: null, signal: null, spawnError: error.message };
        resolve(run.exitInfo);
      }
    });
    child.once('exit', (code, signal) => {
      if (run.exited) {
        return;
      }
      run.exited = true;
      run.exitInfo = { code, signal, spawnError: null };
      // Let the pipes drain so the stderr tail is complete.
      const timer = setTimeout(() => resolve(run.exitInfo), BACKEND_OUTPUT_DRAIN_MS);
      child.once('close', () => {
        clearTimeout(timer);
        resolve(run.exitInfo);
      });
    });
  });
  run.exitPromise.then(() => handleBackendExit(run));
  return run;
}

function handleBackendExit(run) {
  const status = describeExitStatus(run.exitInfo);
  console.log(`Backend process exited (${status})`);
  appendMainLog('warn', 'backend', `Backend process exited (${status})`);
  removeDiscoveryFile(run.instance);
  if (!run.ready || run.stopRequested || isQuitting || backendRun !== run) {
    return;
  }
  const message = `The OCR backend stopped unexpectedly (${status}).`;
  setBackendState('exited', {
    message,
    code: run.exitInfo.code,
    stderrTail: tailLines(run.stderrTail.toString())
  });
  setStartupStatus('backend-exited', message, 100, 'error');
}

// The backend writes the discovery file only after it has bound its port. Until
// the file names this launch, whatever listens on the port may be another
// program that took it first, so it must not be sent the token.
function backendAnnouncedPort(run) {
  const record = readJsonFile(getDiscoveryFilePath());
  return Boolean(record) && record.instance === run.instance && record.port === run.port;
}

// Ready means /health answers 'ok' with this launch's instance id while the
// process is alive. There is no fixed deadline while it is alive (first loads
// can be slow), only a hard cap; an exit fails the start at once.
async function waitForBackendReady(run) {
  const startedAt = Date.now();
  let slowStartNoticeShown = false;
  for (;;) {
    if (run.exited) {
      await run.exitPromise;
      const stderrTail = tailLines(run.stderrTail.toString());
      const { kind, message } = describeStartupExit({ ...run.exitInfo, stderrTail });
      throw backendStartError(kind, message, { exitCode: run.exitInfo.code, stderrTail });
    }
    const elapsed = Date.now() - startedAt;
    if (elapsed >= BACKEND_READY_TIMEOUT_MS) {
      throw backendStartError(
        'timeout',
        `The OCR backend did not become ready within ${Math.round(BACKEND_READY_TIMEOUT_MS / 60000)} minutes.`,
        { stderrTail: tailLines(run.stderrTail.toString()) }
      );
    }
    if (!slowStartNoticeShown && elapsed >= BACKEND_SLOW_START_NOTICE_MS) {
      slowStartNoticeShown = true;
      setStartupStatus('backend-launch', 'OCR backend is still starting…', 97);
    }

    let verdict = 'starting';
    if (backendAnnouncedPort(run)) {
      try {
        const response = await run.client.get('/health', { timeout: BACKEND_HEALTH_TIMEOUT_MS });
        verdict = evaluateHealth(response.data, run.instance);
      } catch (error) {
        // Not answering yet.
      }
    }
    if (verdict === 'ready' && !run.exited) {
      return;
    }
    if (verdict === 'foreign') {
      throw backendStartError(
        'foreign',
        `A different server answered on the OCR backend's port ${run.port} (unexpected instance id); it was not used.`
      );
    }
    await Promise.race([delay(BACKEND_READY_POLL_MS), run.exitPromise]);
  }
}

// Ask a backend process to stop; optionally wait for it (escalating to SIGKILL).
async function stopBackendProcess(run, { waitForExit = false } = {}) {
  if (!run) {
    return;
  }
  if (!run.exited) {
    run.stopRequested = true;
    appendMainLog('info', 'backend', 'Stopping backend process');
    run.child.kill();
  }
  if (!waitForExit) {
    return;
  }
  if (!(await settlesWithin(run.exitPromise, BACKEND_STOP_TIMEOUT_MS))) {
    run.child.kill('SIGKILL');
    await settlesWithin(run.exitPromise, BACKEND_STOP_TIMEOUT_MS);
  }
}

// A port taken between picking and binding: the backend exits with code 98,
// or another server answers on it first.
function isPortConflict(error) {
  return (error.kind === 'bind' && error.exitCode === BIND_ERROR_EXIT_CODE) || error.kind === 'foreign';
}

function throwIfQuitting() {
  if (isQuitting) {
    throw backendStartError('quitting', 'The app is quitting.');
  }
}

// Launch the backend and wait until it is ready; a port conflict gets one
// retry with a new port.
async function launchBackend(spec, paths) {
  setStartupStatus(
    'backend-launch',
    spec.isMock ? 'Launching mock backend service...' : 'Launching OCR backend service...',
    96
  );
  for (let attempt = 1; ; attempt += 1) {
    throwIfQuitting();
    const run = await spawnBackendProcess(spec, paths);
    backendRun = run;
    try {
      await waitForBackendReady(run);
    } catch (error) {
      await stopBackendProcess(run, { waitForExit: true });
      if (isPortConflict(error) && attempt === 1 && !isQuitting) {
        appendMainLog('warn', 'backend', `${error.message} Retrying on another port.`);
        continue;
      }
      throw error;
    }
    run.ready = true;
    console.log('Python server is ready!');
    setBackendState('ready', { message: 'OCR backend is ready' });
    setStartupStatus('ready', 'Application is ready', 100, 'ready');
    return;
  }
}

/**
 * Start the backend. The initial start also applies startup retention and
 * prepares the launch (Python setup in packaged builds); a restart replaces
 * the current process without either, with a new port, token and instance.
 * Concurrent callers share one in-flight start.
 */
function startBackend({ initial }) {
  if (backendStartPromise) {
    return backendStartPromise;
  }
  backendStartPromise = (async () => {
    const paths = getAppPaths();
    if (initial) {
      console.log('Starting Python OCR server...');
      setStartupStatus('backend-init', 'Preparing backend startup...', 5);
      runStartupRetention(paths);
    } else {
      setBackendState('restarting', { message: 'Restarting OCR backend...' });
      await stopBackendProcess(backendRun, { waitForExit: true });
    }
    if (!backendLaunchSpec) {
      backendLaunchSpec = await prepareBackendLaunch(paths);
    }
    // Setup can take minutes; do not launch into a quitting app.
    throwIfQuitting();
    await launchBackend(backendLaunchSpec, paths);
  })()
    .catch((error) => {
      noteRuntimeImportFailure(error);
      setBackendState('error', {
        message: getStartupErrorMessage(error),
        code: getStartupErrorCode(error),
        hint: typeof error.hint === 'string' ? error.hint : '',
        stderrTail: error.stderrTail || ''
      });
      setStartupStatus('error', `Startup failed: ${error.message}`, 100, 'error');
      throw error;
    })
    .finally(() => {
      backendStartPromise = null;
    });
  return backendStartPromise;
}

function restartBackend() {
  return startBackend({ initial: false });
}

// Bring back a backend that stopped after it was ready. A failed start is left
// to the user (restartBackend), so reopening a window never re-runs a failing setup.
function ensureBackendRunning() {
  if (backendStartPromise || isQuitting || backendState.state !== 'exited') {
    return;
  }
  restartBackend().catch((error) => {
    console.error('Backend restart failed:', error);
  });
}

// True while the backend loads the model, runs OCR or works through the queue.
async function isBackendBusy() {
  const client = getReadyBackendClient();
  if (!client) {
    return false;
  }
  try {
    const [queue, progress] = await Promise.all([
      client.get('/queue/status', { timeout: BACKEND_HEALTH_TIMEOUT_MS }),
      client.get('/progress', { timeout: BACKEND_HEALTH_TIMEOUT_MS })
    ]);
    return Boolean(queue.data?.is_processing) || ['loading', 'processing'].includes(progress.data?.status);
  } catch (error) {
    return false;
  }
}

// On Windows and Linux the app quits with its last window, which stops a
// running OCR job or queue, so closing the window asks first while one runs.
// (On macOS the app and its backend keep running without windows.) An explicit
// quit does not ask.
function confirmCloseWhileBusy(browserWindow) {
  if (process.platform === 'darwin') {
    return;
  }
  let closeConfirmed = false;
  let checking = false;
  // Windows is shutting down or logging off: never hold the window open.
  browserWindow.on('session-end', () => {
    closeConfirmed = true;
  });
  browserWindow.on('close', (event) => {
    if (closeConfirmed || isQuitting) {
      return;
    }
    event.preventDefault();
    if (checking) {
      return;
    }
    checking = true;
    (async () => {
      if (await isBackendBusy() && !browserWindow.isDestroyed()) {
        const { response } = await dialog.showMessageBox(browserWindow, {
          type: 'warning',
          title: 'OCR Still Running',
          message: 'OCR is still running',
          detail: 'Closing the window quits the app and stops the current OCR job or queue.',
          buttons: ['Quit', 'Cancel'],
          defaultId: 1,
          cancelId: 1,
          noLink: true
        });
        return response === 0;
      }
      return true;
    })()
      .catch(() => true)
      .then((proceed) => {
        checking = false;
        if (proceed && !browserWindow.isDestroyed()) {
          closeConfirmed = true;
          browserWindow.close();
        }
      });
  });
}

// At most maxChars of text: the head, an ellipsis line, and the tail.
function capDialogText(text, maxChars) {
  const value = String(text || '');
  if (value.length <= maxChars) {
    return value;
  }
  const head = Math.floor(maxChars * 0.4);
  const tail = maxChars - head;
  return `${value.slice(0, head)}\n…\n${value.slice(-tail)}`;
}

// The dialog stays small: the full log is in the window's Details and in Export Diagnostics.
function showStartupError(error) {
  if (error.code === 'setup_cancelled') {
    return;
  }
  // The same one-line summary as the window's startup panel, then the raw text.
  const described = describeStartupFailure(error.message);
  const detail = [described.summary];
  if (described.details) {
    detail.push('', 'Details:', capDialogText(described.details, 600));
  }
  if (error.hint) {
    detail.push('', error.hint);
  }
  if (error.stage === 'setup') {
    if (error.stderrTail) {
      detail.push('', 'Last setup output:', error.stderrTail);
    }
  } else if (error.stderrTail) {
    detail.push('', 'Last backend output:', capDialogText(error.stderrTail, 400));
  }
  detail.push('', 'The app will remain open: the window shows the details, and Export Diagnostics saves the full log.');
  const options = {
    type: 'error',
    title: 'Startup Error',
    message: error.code === 'unsupported_hardware'
      ? 'This computer cannot run DeepSeek OCR'
      : 'Failed to start the OCR backend',
    detail: detail.join('\n'),
    buttons: ['OK']
  };
  // Not showErrorBox: that blocks the main process until it is dismissed.
  const parent = mainWindow && !mainWindow.isDestroyed() ? mainWindow : null;
  (parent ? dialog.showMessageBox(parent, options) : dialog.showMessageBox(options)).catch(() => {});
}

function parseMarkdownImageNames(markdownText) {
  const imageRegex = /!\[[^\]]*\]\(images\/([^)]+)\)/g;
  const imageNames = new Set();
  let match = imageRegex.exec(markdownText || '');
  while (match) {
    const safeName = path.basename(match[1]);
    if (safeName) {
      imageNames.add(safeName);
    }
    match = imageRegex.exec(markdownText || '');
  }
  return Array.from(imageNames);
}

function rememberDocumentNames(filePaths) {
  for (const filePath of filePaths) {
    if (typeof filePath === 'string' && filePath) {
      sessionDocumentNames.add(path.basename(filePath));
    }
  }
}

// Tell the user what the bundle holds before anything is written.
// Resolves { includeLogs } or null when the user cancels.
async function confirmDiagnosticsExport() {
  const options = {
    type: 'info',
    title: 'Export Diagnostics',
    message: 'Save a diagnostics bundle?',
    detail: [
      'The ZIP file contains:',
      '• diagnostics.json: app version and source commit, system versions, startup and backend state, data folder locations, ' +
        'setup and disk-space checks, retention settings, and the backend\'s model, cache and queue status.',
      '• main-logs.json and backend-logs.txt: recent app and backend log lines (only with "Include recent logs").',
      '',
      'Your home folder is shown as ~ and document file names are replaced by anonymous IDs. ' +
        'OCR text and page images are not included.'
    ].join('\n'),
    buttons: ['Save…', 'Cancel'],
    defaultId: 0,
    cancelId: 1,
    noLink: true,
    checkboxLabel: 'Include recent logs',
    checkboxChecked: true
  };
  const parent = mainWindow && !mainWindow.isDestroyed() ? mainWindow : null;
  const { response, checkboxChecked } = parent
    ? await dialog.showMessageBox(parent, options)
    : await dialog.showMessageBox(options);
  return response === 0 ? { includeLogs: checkboxChecked } : null;
}

async function exportDiagnosticsBundle() {
  const choice = await confirmDiagnosticsExport();
  if (!choice) {
    return { success: false, canceled: true };
  }

  const paths = getAppPaths();
  const preflight = buildPreflightReport(paths);
  const retention = loadRetentionPolicy();
  const setupMarker = readJsonFile(paths.setupMarkerPath);
  const buildInfo = await getBuildInfo();

  let backendDiagnostics = null;
  let backendError = null;
  try {
    const response = await getBackendClient().get('/diagnostics', { timeout: 8000 });
    backendDiagnostics = response.data;
  } catch (error) {
    backendError = error.message;
  }

  const redactor = createRedactor({
    homeDir: os.homedir(),
    fileNames: [...sessionDocumentNames, ...collectFileNames(backendDiagnostics)],
    secrets: backendRun ? [backendRun.token] : []
  });
  const diagnostics = {
    capturedAt: formatLocalTimestamp(),
    timezone: getLocalTimezone(),
    app: {
      version: buildInfo.version,
      gitCommit: buildInfo.gitCommit,
      gitDirty: buildInfo.gitDirty,
      isPackaged: app.isPackaged,
      electron: process.versions.electron,
      node: process.versions.node,
      chrome: process.versions.chrome,
      platform: process.platform,
      arch: process.arch
    },
    startupStatus,
    backendState,
    paths: {
      userData: app.getPath('userData'),
      dataRoot: paths.dataRoot,
      pythonEnvRoot: paths.pythonEnvRoot,
      modelCacheDir: paths.modelCacheDir,
      outputsDir: paths.outputsDir
    },
    setupMarker,
    preflight,
    retention,
    logsIncluded: choice.includeLogs,
    backendDiagnostics: sanitizeBackendDiagnostics(backendDiagnostics),
    backendDiagnosticsError: backendError
  };

  const defaultPath = path.join(app.getPath('downloads'), `deepseek-ocr-diagnostics-${Date.now()}.zip`);
  const saveResult = await dialog.showSaveDialog(mainWindow, {
    title: 'Save Diagnostics Bundle',
    defaultPath,
    filters: [{ name: 'ZIP Archive', extensions: ['zip'] }]
  });

  if (saveResult.canceled || !saveResult.filePath) {
    return { success: false, canceled: true };
  }

  const zip = new JSZip();
  const zipEntryDate = getZipEntryLocalDate();
  zip.file('diagnostics.json', JSON.stringify(redactor.value(diagnostics), null, 2), { date: zipEntryDate });
  if (choice.includeLogs) {
    const mainLogs = getMainLogTail(600).map((entry) => ({ ...entry, message: redactor.text(entry.message) }));
    zip.file('main-logs.json', JSON.stringify(mainLogs, null, 2), { date: zipEntryDate });
    if (backendDiagnostics && Array.isArray(backendDiagnostics.logs_tail)) {
      const backendLogs = backendDiagnostics.logs_tail.map((line) => redactor.text(line));
      zip.file('backend-logs.txt', backendLogs.join(os.EOL), { date: zipEntryDate });
    }
  }

  const buffer = await zip.generateAsync({ type: 'nodebuffer', compression: 'DEFLATE', compressionOptions: { level: 6 } });
  fs.writeFileSync(saveResult.filePath, buffer);
  appendMainLog('info', 'diagnostics', `Saved diagnostics bundle to ${saveResult.filePath}`);
  return { success: true, filePath: saveResult.filePath };
}

// The figures come from the last single run's own folder (outputs/single_…),
// as main recorded it from the backend's answer; never a path from the renderer.
async function saveDocumentZip(markdownText) {
  const runFolder = ipcGuard.getRecordedSingleRunFolder();
  const zip = new JSZip();
  const zipEntryDate = getZipEntryLocalDate();
  zip.file('output.md', markdownText || '', { date: zipEntryDate });

  const imageNames = parseMarkdownImageNames(markdownText || '');
  if (imageNames.length > 0 && runFolder) {
    const imagesDir = path.join(runFolder, 'images');
    const imageFolder = zip.folder('images');
    for (const imageName of imageNames) {
      const imagePath = path.join(imagesDir, imageName);
      // lstat: a link planted in place of a figure is not followed.
      const stats = fs.lstatSync(imagePath, { throwIfNoEntry: false });
      if (stats && stats.isFile()) {
        imageFolder.file(imageName, fs.readFileSync(imagePath), { date: zipEntryDate });
      }
    }
  }

  const saveResult = await dialog.showSaveDialog(mainWindow, {
    title: 'Save OCR ZIP',
    defaultPath: path.join(app.getPath('downloads'), `ocr-output-${Date.now()}.zip`),
    filters: [{ name: 'ZIP Archive', extensions: ['zip'] }]
  });
  if (saveResult.canceled || !saveResult.filePath) {
    return { success: false, canceled: true };
  }

  const buffer = await zip.generateAsync({ type: 'nodebuffer', compression: 'DEFLATE', compressionOptions: { level: 6 } });
  fs.writeFileSync(saveResult.filePath, buffer);
  return { success: true, filePath: saveResult.filePath, imageCount: imageNames.length };
}

async function saveSearchablePdf({ sourcePdfPath, pageLabels, language }) {
  if (!sourcePdfPath || path.extname(sourcePdfPath).toLowerCase() !== '.pdf' || !fs.existsSync(sourcePdfPath)) {
    return { success: false, error: 'A source PDF is required for searchable export.', error_code: 'pdf_invalid' };
  }

  // Missing Tesseract or language data is reported before the user picks a file name.
  const client = getBackendClient();
  const capabilities = (await client.get('/searchable_pdf/capabilities', { timeout: 30000 })).data || {};
  if (!capabilities.tesseract_available) {
    return {
      success: false,
      error: `Searchable PDF export needs Tesseract OCR. ${capabilities.install_hint || ''}`.trim(),
      error_code: 'tesseract_missing',
      data: capabilities
    };
  }
  const selectedLanguage = String(language || capabilities.default_language || 'eng').trim();
  const installed = Array.isArray(capabilities.languages) ? capabilities.languages : [];
  const missing = installed.length ? selectedLanguage.split('+').filter((code) => !installed.includes(code)) : [];
  if (missing.length) {
    return {
      success: false,
      error: `Tesseract has no language data for ${missing.join(', ')}. Installed: ${installed.join(', ')}.`,
      error_code: 'language_missing',
      data: capabilities
    };
  }

  const sourceName = path.basename(sourcePdfPath, path.extname(sourcePdfPath));
  const saveResult = await dialog.showSaveDialog(mainWindow, {
    title: 'Save Searchable PDF',
    defaultPath: path.join(app.getPath('downloads'), `${sourceName}-searchable.pdf`),
    filters: [{ name: 'PDF Document', extensions: ['pdf'] }]
  });
  if (saveResult.canceled || !saveResult.filePath) {
    return { success: false, canceled: true };
  }

  rememberDocumentNames([sourcePdfPath]);
  const FormData = require('form-data');
  const formData = new FormData();
  formData.append('pdf', fs.createReadStream(sourcePdfPath), {
    filename: path.basename(sourcePdfPath),
    contentType: 'application/pdf'
  });
  formData.append('language', selectedLanguage);
  if (Array.isArray(pageLabels)) {
    formData.append('page_labels_json', JSON.stringify(pageLabels));
  }

  const response = await postFormData(client, '/searchable_pdf', formData, {
    responseType: 'arraybuffer',
    timeout: 0
  });

  fs.writeFileSync(saveResult.filePath, Buffer.from(response.data));
  const headers = response.headers || {};
  return {
    success: true,
    filePath: saveResult.filePath,
    language: headers['x-tesseract-language'] || selectedLanguage,
    pagesWithNewText: Number(headers['x-text-layer-pages']) || 0,
    pagesWithExistingText: Number(headers['x-skipped-text-pages']) || 0
  };
}

// IPC Handlers. Every channel is registered through handleIpc, which accepts
// calls only from the app document in the main window, checks each channel's
// arguments (paths must have been chosen by the user in the app) and records
// what main handed out: see lib/ipc-guard.js. A new channel needs a rule there.
const ipcGuard = createIpcGuard({
  ipcMain,
  getTrustedWebContents: () => (mainWindow && !mainWindow.isDestroyed() ? mainWindow.webContents : null),
  appRoot: __dirname,
  getOutputsDir: () => getAppPaths().outputsDir,
  inputExtensions: INPUT_EXTENSIONS,
  log: (level, message) => appendMainLog(level, 'ipc', message)
});
const handleIpc = ipcGuard.handle;

handleIpc('check-server-status', async () => {
  try {
    const response = await getBackendClient().get('/health', { timeout: 2000 });
    return { success: true, data: response.data };
  } catch (error) {
    return { success: false, error: error.message };
  }
});

handleIpc('get-startup-status', async () => startupStatus);

handleIpc('get-backend-state', async () => backendState);

handleIpc('restart-backend', async () => {
  try {
    await restartBackend();
    return { success: true, data: backendState };
  } catch (error) {
    return { success: false, error: error.message, data: backendState };
  }
});

// Stops a running first-run setup; the start then fails with code
// 'setup_cancelled' and Restart OCR engine (restart-backend) runs setup again.
handleIpc('cancel-setup', async () => (cancelSetup() ? { success: true } : { success: false, error: 'No setup is running.' }));

// The renderer's only view of /progress (it never talks to the backend itself).
handleIpc('get-progress', async () => {
  try {
    const response = await getBackendClient().get('/progress', { timeout: BACKEND_HEALTH_TIMEOUT_MS });
    const data = response.data;
    if (!data || typeof data !== 'object' || Array.isArray(data)) {
      return { status: 'unavailable', error: 'Unexpected progress response from the OCR backend' };
    }
    return data;
  } catch (error) {
    return { status: 'unavailable', error: error.message };
  }
});

handleIpc('load-model', async () => {
  try {
    const response = await getBackendClient().post('/load_model');
    return { success: true, data: response.data };
  } catch (error) {
    return backendFailure(error);
  }
});

handleIpc('cancel-model-load', async () => {
  try {
    const response = await getBackendClient().post('/load_model/cancel');
    return { success: true, data: response.data };
  } catch (error) {
    return backendFailure(error);
  }
});

handleIpc('get-model-info', async () => {
  try {
    const response = await getBackendClient().get('/model_info');
    return { success: true, data: response.data };
  } catch (error) {
    return { success: false, error: error.message };
  }
});

// The file types the app takes (lib/input-types.js), for drop checks and messages.
handleIpc('get-supported-input-types', async () => ({ success: true, ...describeSupportedInputTypes() }));

handleIpc('select-image', async () => {
  const result = await dialog.showOpenDialog(mainWindow, {
    properties: ['openFile'],
    filters: getInputDialogFilters()
  });

  if (!result.canceled && result.filePaths.length > 0) {
    return { success: true, filePath: result.filePaths[0] };
  }
  return { success: false };
});

handleIpc('select-images', async () => {
  const result = await dialog.showOpenDialog(mainWindow, {
    properties: ['openFile', 'multiSelections'],
    filters: getInputDialogFilters()
  });

  if (!result.canceled && result.filePaths.length > 0) {
    return { success: true, filePaths: result.filePaths };
  }
  return { success: false };
});

handleIpc('select-folder', async () => {
  const result = await dialog.showOpenDialog(mainWindow, {
    properties: ['openDirectory']
  });

  if (!result.canceled && result.filePaths.length > 0) {
    return { success: true, folderPath: result.filePaths[0] };
  }
  return { success: false };
});

handleIpc('list-folder-inputs', async (event, folderPath) => {
  try {
    if (!folderPath || !fs.existsSync(folderPath)) {
      return { success: false, error: 'Folder does not exist' };
    }
    const entries = fs.readdirSync(folderPath, { withFileTypes: true });
    const { files, skipped, skippedFolders } = classifyFolderEntries(entries, INPUT_EXTENSIONS);
    return {
      success: true,
      filePaths: files.map((name) => path.join(folderPath, name)),
      skipped,
      skippedFolders
    };
  } catch (error) {
    return { success: false, error: error.message };
  }
});

// Opens the folder of the last queue run (target 'queue') or the last single
// OCR run (target 'single'), as main recorded it from the backend's answer,
// or else the outputs folder; never a path from the renderer.
handleIpc('open-folder', async (event, target) => {
  try {
    const { outputsDir } = getAppPaths();
    const runFolder = target === 'single'
      ? ipcGuard.getRecordedSingleRunFolder()
      : ipcGuard.getRecordedQueueFolder();
    let folder = outputsDir;
    if (runFolder) {
      try {
        // lstat: a folder that was replaced by a link is not followed.
        if (fs.lstatSync(runFolder).isDirectory()) {
          folder = runFolder;
        }
      } catch (error) {
        // Removed since (e.g. by retention cleanup): open the outputs folder.
      }
    }
    if (folder === outputsDir) {
      ensureDirectory(outputsDir);
    }
    const openError = await shell.openPath(folder);
    return openError ? { success: false, error: openError } : { success: true };
  } catch (error) {
    return { success: false, error: error.message };
  }
});

// Links the user clicks in OCR results; see openExternalSafe().
handleIpc('open-external', async (event, url) => {
  try {
    const outcome = await openExternalSafe(url);
    if (outcome === 'refused') {
      return { success: false, error: 'Only https links can be opened.' };
    }
    return { success: outcome === 'opened', canceled: outcome === 'canceled' };
  } catch (error) {
    return { success: false, error: error.message };
  }
});

// Called by preload.js only, with the path of a File the user dropped
// (webUtils.getPathForFile). The guard checks it is an existing image or PDF
// and approves it, like a file picked in the dialog.
handleIpc('approve-dropped-file', async (event, filePath) => ({ success: true, filePath }));

handleIpc('perform-ocr', async (event, {
  imagePath,
  promptType,
  baseSize,
  imageSize,
  cropMode,
  pdfPageRange
}) => {
  try {
    const stats = imagePath ? fs.statSync(imagePath, { throwIfNoEntry: false }) : null;
    if (!stats || !stats.isFile()) {
      return { success: false, error: `File not found: ${path.basename(String(imagePath || ''))}`, error_code: 'file_missing' };
    }
    rememberDocumentNames([imagePath]);
    const FormData = require('form-data');
    const formData = new FormData();
    formData.append('image', fs.createReadStream(imagePath), {
      filename: path.basename(imagePath),
      contentType: getInputMimeType(imagePath)
    });
    formData.append('prompt_type', promptType || 'document');
    formData.append('base_size', String(baseSize || 1024));
    formData.append('image_size', String(imageSize || 768));
    formData.append('crop_mode', cropMode ? 'true' : 'false');
    if (pdfPageRange) {
      formData.append('pdf_page_range', String(pdfPageRange));
    }

    const response = await postFormData(getBackendClient(), '/ocr', formData);
    return { success: true, data: response.data };
  } catch (error) {
    console.error('OCR Error:', error.message);
    return backendFailure(error);
  }
});

// Queue operations
handleIpc('add-to-queue', async (event, {
  filePaths,
  promptType,
  baseSize,
  imageSize,
  cropMode,
  pdfPageRange
}) => {
  try {
    const selected = Array.isArray(filePaths) ? filePaths.filter((filePath) => typeof filePath === 'string' && filePath) : [];
    rememberDocumentNames(selected);
    const files = [];
    const unreadable = [];
    for (const filePath of selected) {
      const stats = fs.statSync(filePath, { throwIfNoEntry: false });
      if (stats && stats.isFile()) {
        files.push({ path: filePath, name: path.basename(filePath), size: stats.size });
      } else {
        unreadable.push(...skippedEntries([{ name: path.basename(filePath) }], 'File not found', 'file_missing'));
      }
    }

    // Large selections go in several requests, each well under the backend's upload limits.
    const FormData = require('form-data');
    const client = getBackendClient();
    const batches = planUploadBatches(files);
    const outcomes = [];
    for (let index = 0; index < batches.length; index += 1) {
      const batch = batches[index];
      const formData = new FormData();
      for (const file of batch) {
        formData.append('files', fs.createReadStream(file.path), {
          filename: file.name,
          contentType: getInputMimeType(file.path)
        });
      }
      formData.append('prompt_type', promptType || 'document');
      formData.append('base_size', String(baseSize || 1024));
      formData.append('image_size', String(imageSize || 768));
      formData.append('crop_mode', cropMode ? 'true' : 'false');
      if (pdfPageRange) {
        formData.append('pdf_page_range', String(pdfPageRange));
      }

      let body;
      try {
        body = (await postFormData(client, '/queue/add', formData)).data || {};
        outcomes.push({ ok: true, data: body });
      } catch (error) {
        const failure = backendFailure(error);
        outcomes.push({ ok: false, failure, files: batch });
        if (failure.error_code === 'backend_unreachable') {
          // Earlier batches stay added; the rest of the selection is reported as not sent.
          for (const rest of batches.slice(index + 1)) {
            outcomes.push({ ok: false, failure, files: rest });
          }
          break;
        }
        body = failure.data || {};
      }
      if (body.queue_full && index + 1 < batches.length) {
        const queueFull = { error: 'The queue is full; this file was not added.', error_code: 'too_large' };
        for (const rest of batches.slice(index + 1)) {
          outcomes.push({ ok: false, failure: queueFull, files: rest });
        }
        break;
      }
    }
    return mergeQueueAddOutcomes(outcomes, unreadable);
  } catch (error) {
    console.error('Add to queue error:', error.message);
    return backendFailure(error);
  }
});

handleIpc('get-queue-status', async () => {
  try {
    const response = await getBackendClient().get('/queue/status');
    return { success: true, data: response.data };
  } catch (error) {
    return backendFailure(error);
  }
});

handleIpc('process-queue', async () => {
  try {
    const response = await getBackendClient().post('/queue/process', {}, {
      timeout: 0 // No timeout for queue processing
    });
    return { success: true, data: response.data };
  } catch (error) {
    console.error('Process queue error:', error.message);
    return backendFailure(error);
  }
});

handleIpc('clear-queue', async () => {
  try {
    const response = await getBackendClient().post('/queue/clear');
    return { success: true, data: response.data };
  } catch (error) {
    return backendFailure(error);
  }
});

handleIpc('remove-from-queue', async (event, itemId) => {
  try {
    const response = await getBackendClient().delete(`/queue/remove/${encodeURIComponent(String(itemId))}`);
    return { success: true, data: response.data };
  } catch (error) {
    return backendFailure(error);
  }
});

handleIpc('pause-queue', async () => {
  try {
    const response = await getBackendClient().post('/queue/pause');
    return { success: true, data: response.data };
  } catch (error) {
    return backendFailure(error);
  }
});

handleIpc('resume-queue', async () => {
  try {
    const response = await getBackendClient().post('/queue/resume');
    return { success: true, data: response.data };
  } catch (error) {
    return backendFailure(error);
  }
});

handleIpc('cancel-queue', async () => {
  try {
    const response = await getBackendClient().post('/queue/cancel');
    return { success: true, data: response.data };
  } catch (error) {
    return backendFailure(error);
  }
});

handleIpc('retry-failed-queue', async () => {
  try {
    const response = await getBackendClient().post('/queue/retry_failed');
    return { success: true, data: response.data };
  } catch (error) {
    return backendFailure(error);
  }
});

handleIpc('retry-queue-item', async (event, itemId) => {
  try {
    const response = await getBackendClient().post(`/queue/retry/${itemId}`);
    return { success: true, data: response.data };
  } catch (error) {
    return backendFailure(error);
  }
});

// Per-item queue actions. The renderer names the item by id; its folder and
// result file come from the backend's /queue/status answer and must lie inside
// the outputs folder (lib/queue-item-results.js).
const MAX_COPIED_RESULT_BYTES = 32 * 1024 * 1024;

async function resolveQueueItem(itemId, { needFile = false } = {}) {
  const response = await getBackendClient().get('/queue/status');
  const item = findQueueItem(response.data, itemId);
  return resolveQueueItemResult(item, { outputsDir: getAppPaths().outputsDir, needFile });
}

function queueItemFailure(resolved) {
  return { success: false, error: resolved.error, error_code: resolved.errorCode };
}

handleIpc('open-queue-item-folder', async (event, itemId) => {
  try {
    const resolved = await resolveQueueItem(itemId);
    if (resolved.error) {
      return queueItemFailure(resolved);
    }
    const openError = await shell.openPath(resolved.folder);
    return openError ? { success: false, error: openError } : { success: true };
  } catch (error) {
    return backendFailure(error);
  }
});

handleIpc('show-queue-item-result', async (event, itemId) => {
  try {
    const resolved = await resolveQueueItem(itemId, { needFile: true });
    if (resolved.error) {
      return queueItemFailure(resolved);
    }
    shell.showItemInFolder(resolved.file);
    return { success: true };
  } catch (error) {
    return backendFailure(error);
  }
});

// The text of a resolved result file. O_NOFOLLOW (where the OS has it): a
// link put in place of the file since it was checked is not followed.
async function readResultText(file) {
  const handle = await fs.promises.open(file, fs.constants.O_RDONLY | (fs.constants.O_NOFOLLOW || 0));
  try {
    const stats = await handle.stat();
    if (!stats.isFile()) {
      return { error: 'The result file of this item was moved or deleted.', errorCode: 'file_missing' };
    }
    if (stats.size > MAX_COPIED_RESULT_BYTES) {
      return { error: 'This result is too large to copy. Open its folder instead.', errorCode: 'result_too_large' };
    }
    return { text: await handle.readFile({ encoding: 'utf8' }) };
  } finally {
    await handle.close();
  }
}

// main writes the clipboard: the renderer never reads result files itself.
handleIpc('copy-queue-item-result', async (event, itemId) => {
  let resolved;
  try {
    resolved = await resolveQueueItem(itemId, { needFile: true });
  } catch (error) {
    return backendFailure(error);
  }
  if (resolved.error) {
    return queueItemFailure(resolved);
  }
  let outcome;
  try {
    outcome = await readResultText(resolved.file);
  } catch (error) {
    appendMainLog('warn', 'queue', `Could not read a queue result: ${error.code || error.message}`);
    outcome = { error: 'The result file of this item could not be read.', errorCode: 'file_unreadable' };
  }
  if (outcome.error) {
    return queueItemFailure(outcome);
  }
  clipboard.writeText(outcome.text);
  return { success: true, characters: outcome.text.length };
});

handleIpc('run-preflight-check', async () => {
  try {
    const paths = getAppPaths();
    let hardware = null;
    try {
      hardware = await detectHardware(paths);
    } catch (error) {
      appendMainLog('warn', 'setup', `Hardware detection failed: ${error.message}`);
    }
    const report = buildPreflightReport(paths, hardware);
    return {
      success: true,
      data: {
        ...report,
        retentionPolicy: loadRetentionPolicy()
      }
    };
  } catch (error) {
    return { success: false, error: error.message };
  }
});

handleIpc('export-diagnostics', async () => {
  try {
    return await exportDiagnosticsBundle();
  } catch (error) {
    return { success: false, error: error.message };
  }
});

handleIpc('save-document-zip', async (event, { markdownText }) => {
  try {
    return await saveDocumentZip(markdownText || '');
  } catch (error) {
    return { success: false, error: error.message };
  }
});

handleIpc('save-searchable-pdf', async (event, payload) => {
  try {
    return await saveSearchablePdf(payload || {});
  } catch (error) {
    return backendFailure(error);
  }
});

handleIpc('get-searchable-pdf-capabilities', async () => {
  try {
    const response = await getBackendClient().get('/searchable_pdf/capabilities', { timeout: 30000 });
    return { success: true, data: response.data };
  } catch (error) {
    return backendFailure(error);
  }
});

handleIpc('get-retention-policy', async () => {
  try {
    const { policy, startupCleanupNeedsConfirmation } = loadRetentionPolicyState();
    return {
      success: true,
      data: policy,
      notices: {
        startupCleanupNeedsConfirmation,
        lastStartupCleanup: lastStartupCleanupReport,
        outputsDir: getAppPaths().outputsDir
      }
    };
  } catch (error) {
    return { success: false, error: error.message };
  }
});

handleIpc('update-retention-policy', async (event, request) => {
  try {
    const savedPolicy = saveRetentionPolicy(request || {});
    return { success: true, data: savedPolicy };
  } catch (error) {
    return { success: false, error: error.message, errorCode: error.code || null };
  }
});

// Read-only: the exact runs a cleanup with these limits (default: the saved
// policy's) would delete now. Nothing is deleted.
handleIpc('preview-retention-cleanup', async (event, request) => {
  try {
    const paths = getAppPaths();
    return { success: true, data: previewRetentionCleanup(paths.outputsDir, resolveRetentionCriteria(request)) };
  } catch (error) {
    return { success: false, error: error.message };
  }
});

// request: {runIds, outputRetentionDays, maxQueueRuns}. Deletes only the run
// ids the user confirmed from a preview that still match the limits.
handleIpc('apply-retention-cleanup', async (event, request) => {
  try {
    const runIds = request && Array.isArray(request.runIds) ? request.runIds : null;
    if (!runIds) {
      return {
        success: false,
        errorCode: 'confirmation_required',
        error: 'Nothing was deleted: confirm the list of runs to delete first.'
      };
    }
    const paths = getAppPaths();
    const report = runRetentionCleanup(paths, resolveRetentionCriteria(request), runIds);
    report.chromiumCacheCleared = await clearChromiumHttpCache('retention cleanup');
    return { success: true, data: report };
  } catch (error) {
    return { success: false, error: error.message };
  }
});

// App lifecycle
// Registered before 'ready' so a Dock click works even during first-run setup.
app.on('activate', reopenMainWindow);
app.on('web-contents-created', (event, contents) => lockNavigation(contents));

app.whenReady().then(async () => {
  // First, before any web contents exists: with no spellchecker languages
  // Chromium never downloads Hunspell dictionaries (it would on Linux).
  session.defaultSession.setSpellCheckerLanguages([]);
  configureDefaultSession();
  Menu.setApplicationMenu(Menu.buildFromTemplate(buildApplicationMenuTemplate({
    appName: app.name,
    isPackaged: app.isPackaged,
    platform: process.platform,
    openUrl: (url) => {
      openExternalSafe(url).catch((error) => appendMainLog('warn', 'navigation', `Could not open ${url}: ${error.message}`));
    }
  })));
  setAboutPanelBuildInfo().catch((error) => appendMainLog('warn', 'about', `Could not read the build info: ${error.message}`));
  // Drop document pages cached by the previous session; window creation does not wait for it.
  void clearChromiumHttpCache('startup');
  createWindow();

  try {
    await startBackend({ initial: true });
  } catch (error) {
    console.error('Failed to start Python server:', error);
    if (!isQuitting) {
      showStartupError(error);
    }
  }
});

app.on('window-all-closed', function () {
  // On macOS the app stays alive without windows, and so does the backend with
  // its loaded model and any running queue; 'activate' brings a window back.
  if (process.platform !== 'darwin') app.quit();
});

app.on('before-quit', () => {
  isQuitting = true;
  // uv would otherwise keep downloading into the data root after the app quit.
  cancelSetup();
  const run = backendRun;
  if (run) {
    void stopBackendProcess(run);
    removeDiscoveryFile(run.instance);
  }
});
