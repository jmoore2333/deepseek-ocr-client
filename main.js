const { app, BrowserWindow, Menu, ipcMain, dialog, net, shell, session, protocol } = require('electron');
const path = require('path');
const { spawn, spawnSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const crypto = require('crypto');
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
  DEFAULT_RETENTION_POLICY,
  applyRetentionPolicy,
  getDirectorySize,
  normalizeRetentionPolicy
} = require('./lib/retention');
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

let mainWindow;
const TORCH_PRIMARY_PACKAGES = ['torch>=2.6.0', 'torchvision>=0.21.0', 'torchaudio>=2.6.0'];
const TORCH_FALLBACK_PACKAGES = ['torch>=2.4.0', 'torchvision>=0.19.0', 'torchaudio>=2.4.0'];
const MLX_PACKAGES = ['mlx', 'mlx-vlm>=0.3.0'];
const INPUT_MIME_TYPES = {
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.gif': 'image/gif',
  '.bmp': 'image/bmp',
  '.webp': 'image/webp',
  '.pdf': 'application/pdf'
};
const RETENTION_POLICY_FILE = 'retention-policy.json';
const PREFLIGHT_ESTIMATES = {
  pythonRuntimeBytes: 1600 * 1024 * 1024,
  dependencyBytes: 1800 * 1024 * 1024,
  modelBytes: 7800 * 1024 * 1024,
  scratchBytes: 2200 * 1024 * 1024
};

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
let backendState = { state: 'starting', message: 'Starting OCR backend...', code: null, stderrTail: '' };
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

// state: 'starting' | 'ready' | 'exited' | 'restarting' | 'error'
function setBackendState(state, { message = '', code = null, stderrTail = '' } = {}) {
  backendState = { state, message, code, stderrTail };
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

function getMimeTypeForFile(filePath) {
  const ext = path.extname(filePath).toLowerCase();
  return INPUT_MIME_TYPES[ext] || 'application/octet-stream';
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
    requirementsFile: path.join(runtimeRoot, 'requirements.txt'),
    dataRoot,
    pythonEnvRoot,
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

function loadRetentionPolicy() {
  const existing = readJsonFile(getRetentionPolicyPath());
  if (!existing) {
    return { ...DEFAULT_RETENTION_POLICY };
  }
  return normalizeRetentionPolicy(existing);
}

function saveRetentionPolicy(policy) {
  const normalized = normalizeRetentionPolicy(policy);
  writeJsonFile(getRetentionPolicyPath(), normalized);
  return normalized;
}

function runRetentionCleanup(paths, policy) {
  const report = {
    ...applyRetentionPolicy(paths.outputsDir, policy),
    scannedAt: formatLocalTimestamp()
  };
  appendMainLog('info', 'retention', `Applied retention policy: ${JSON.stringify(report)}`);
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

function buildPreflightReport(paths) {
  const setupMarker = readJsonFile(paths.setupMarkerPath);
  const hasManagedEnv = Boolean(setupMarker && fs.existsSync(paths.venvPython));
  const pythonEnvBytes = getDirectorySize(paths.pythonEnvRoot);
  const modelCacheBytes = getDirectorySize(paths.modelCacheDir);
  const modelLikelyPresent = modelCacheBytes > (800 * 1024 * 1024);
  const freeBytes = statDiskFreeBytes(paths.dataRoot);

  const pythonSetupBytes = PREFLIGHT_ESTIMATES.pythonRuntimeBytes + PREFLIGHT_ESTIMATES.dependencyBytes;
  const expectedDownloadBytes = (hasManagedEnv ? 0 : pythonSetupBytes) + (modelLikelyPresent ? 0 : PREFLIGHT_ESTIMATES.modelBytes);
  const expectedRequiredBytes = expectedDownloadBytes + PREFLIGHT_ESTIMATES.scratchBytes;
  const diskOk = freeBytes === null ? null : freeBytes >= expectedRequiredBytes;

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
    setupComplete: hasManagedEnv,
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

function sha256File(filePath) {
  const hash = crypto.createHash('sha256');
  hash.update(fs.readFileSync(filePath));
  return hash.digest('hex');
}

function parseRequirementsFile(requirementsFile) {
  const lines = fs.readFileSync(requirementsFile, 'utf-8').split(/\r?\n/);
  const requirements = [];
  for (const line of lines) {
    const stripped = line.split('#', 1)[0].trim();
    if (stripped) {
      requirements.push(stripped);
    }
  }
  return requirements;
}

function removeTorchRequirements(requirements) {
  return requirements.filter((value) => {
    const lower = value.toLowerCase();
    return !lower.startsWith('torch') && !lower.startsWith('torchvision') && !lower.startsWith('torchaudio');
  });
}

function getUvSetupEnv(paths) {
  return {
    ...process.env,
    UV_CACHE_DIR: paths.uvCacheDir,
    UV_HTTP_TIMEOUT: process.env.UV_HTTP_TIMEOUT || '180',
    PIP_CACHE_DIR: paths.pipCacheDir
  };
}

function resolveUvBinaryPath(paths) {
  if (!fs.existsSync(paths.uvBinary)) {
    throw new Error(
      `Bundled uv binary not found at ${paths.uvBinary}. Run scripts/download-uv for this platform before building.`
    );
  }
  if (process.platform !== 'win32') {
    try {
      fs.chmodSync(paths.uvBinary, 0o755);
    } catch (error) {
      // Best effort: if chmod fails, spawn may still work depending on file mode.
    }
  }
  return paths.uvBinary;
}

function runCommand(command, args, options = {}) {
  const { env = process.env, cwd = undefined, logPrefix = '' } = options;
  const maxCapture = 20000;
  const appendCaptured = (current, chunk) => {
    const combined = current + chunk;
    if (combined.length <= maxCapture) {
      return combined;
    }
    return combined.slice(combined.length - maxCapture);
  };

  return new Promise((resolve, reject) => {
    const child = spawn(command, args, {
      env,
      cwd,
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe']
    });

    let stdout = '';
    let stderr = '';

    child.stdout.on('data', (data) => {
      const text = data.toString();
      stdout = appendCaptured(stdout, text);
      if (logPrefix) {
        for (const line of text.split(/\r?\n/)) {
          if (line) {
            console.log(`${logPrefix}${line}`);
            appendMainLog('info', 'setup', `${logPrefix}${line}`);
          }
        }
      } else {
        process.stdout.write(text);
        for (const line of text.split(/\r?\n/)) {
          if (line) {
            appendMainLog('info', 'process', line);
          }
        }
      }
    });

    child.stderr.on('data', (data) => {
      const text = data.toString();
      stderr = appendCaptured(stderr, text);
      if (logPrefix) {
        for (const line of text.split(/\r?\n/)) {
          if (line) {
            console.log(`${logPrefix}${line}`);
            appendMainLog('warn', 'setup', `${logPrefix}${line}`);
          }
        }
      } else {
        process.stderr.write(text);
        for (const line of text.split(/\r?\n/)) {
          if (line) {
            appendMainLog('warn', 'process', line);
          }
        }
      }
    });

    child.on('error', (error) => {
      reject(new Error(`Command failed to start: ${command} ${args.join(' ')} (${error.message})`));
    });

    child.on('close', (code) => {
      if (code !== 0) {
        reject(
          new Error(
            `Command failed (${code}): ${command} ${args.join(' ')}\n` +
            `${stderr || stdout}`.trim()
          )
        );
        return;
      }
      resolve({ stdout, stderr });
    });
  });
}

function findStandalonePython(pythonInstallDir) {
  if (!fs.existsSync(pythonInstallDir)) {
    throw new Error(`Python install directory not found: ${pythonInstallDir}`);
  }

  const candidates = fs
    .readdirSync(pythonInstallDir, { withFileTypes: true })
    .filter((entry) => entry.isDirectory() && entry.name.startsWith('cpython-'))
    .map((entry) => path.join(pythonInstallDir, entry.name))
    .sort()
    .reverse();

  for (const installRoot of candidates) {
    const binaryCandidates = process.platform === 'win32'
      ? [path.join(installRoot, 'python.exe')]
      : [path.join(installRoot, 'bin', 'python3'), path.join(installRoot, 'bin', 'python')];

    for (const binaryPath of binaryCandidates) {
      if (fs.existsSync(binaryPath)) {
        return binaryPath;
      }
    }
  }

  throw new Error(`Could not locate standalone Python under ${pythonInstallDir}`);
}

function detectGpuTarget() {
  if (process.platform === 'darwin' && process.arch === 'arm64') {
    return {
      id: 'mlx',
      displayName: 'Apple Silicon (MLX)',
      torchIndexUrl: null
    };
  }

  const nvidiaSmi = spawnSync(
    'nvidia-smi',
    ['--query-gpu=name,compute_cap', '--format=csv,noheader'],
    { windowsHide: true, encoding: 'utf-8' }
  );

  if (nvidiaSmi.status === 0 && nvidiaSmi.stdout) {
    const firstLine = nvidiaSmi.stdout
      .split(/\r?\n/)
      .map((line) => line.trim())
      .find((line) => line.length > 0);

    if (firstLine) {
      const [gpuNameRaw, computeCapRaw] = firstLine.split(',').map((value) => value.trim());
      const gpuName = gpuNameRaw || 'NVIDIA GPU';
      const major = Number.parseInt((computeCapRaw || '').split('.', 1)[0], 10);
      const cudaVariant = Number.isFinite(major) && major < 5 ? 'cu118' : 'cu124';
      return {
        id: `cuda-${cudaVariant}`,
        displayName: `${gpuName} (${cudaVariant})`,
        torchIndexUrl: `https://download.pytorch.org/whl/${cudaVariant}`
      };
    }
  }

  if (process.platform === 'darwin') {
    return {
      id: 'cpu',
      displayName: 'CPU (macOS Intel)',
      torchIndexUrl: 'https://download.pytorch.org/whl/cpu'
    };
  }

  return {
    id: 'cpu',
    displayName: 'CPU',
    torchIndexUrl: 'https://download.pytorch.org/whl/cpu'
  };
}

async function installTorchWithFallback(uvBinary, venvPython, gpuTarget, setupEnv) {
  const baseArgs = ['pip', 'install', '--python', venvPython];

  const primaryArgs = [...baseArgs, ...TORCH_PRIMARY_PACKAGES];
  if (gpuTarget.torchIndexUrl) {
    primaryArgs.push('--index-url', gpuTarget.torchIndexUrl);
  }

  try {
    await runCommand(uvBinary, primaryArgs, { env: setupEnv, logPrefix: '[setup] ' });
    return;
  } catch (error) {
    console.log('[setup] Primary torch install failed, trying fallback versions');
  }

  const fallbackArgs = [...baseArgs, ...TORCH_FALLBACK_PACKAGES];
  if (gpuTarget.torchIndexUrl) {
    fallbackArgs.push('--index-url', gpuTarget.torchIndexUrl);
  }
  await runCommand(uvBinary, fallbackArgs, { env: setupEnv, logPrefix: '[setup] ' });
}

async function installMlxDependencies(uvBinary, venvPython, setupEnv) {
  await runCommand(
    uvBinary,
    ['pip', 'install', '--python', venvPython, ...MLX_PACKAGES],
    { env: setupEnv, logPrefix: '[setup] ' }
  );
}

async function installModelFrameworkDependencies(uvBinary, venvPython, gpuTarget, setupEnv) {
  if (gpuTarget.id === 'mlx') {
    await installMlxDependencies(uvBinary, venvPython, setupEnv);
    return;
  }
  await installTorchWithFallback(uvBinary, venvPython, gpuTarget, setupEnv);
}

function getRuntimeVerifySnippet(gpuTarget) {
  if (gpuTarget.id === 'mlx') {
    return [
      'import flask, PIL, transformers, pypdfium2, mlx_vlm',
      'print("runtime=mlx")'
    ].join('; ');
  }
  return [
    'import flask, PIL, transformers, torch, pypdfium2',
    'print(f"runtime=torch torch={torch.__version__}")'
  ].join('; ');
}

async function installNonTorchDependencies(uvBinary, venvPython, requirementsFile, pythonEnvRoot, setupEnv) {
  const requirements = parseRequirementsFile(requirementsFile);
  const filteredRequirements = removeTorchRequirements(requirements);
  if (!filteredRequirements.length) {
    return;
  }

  const tempReqFile = path.join(pythonEnvRoot, '.requirements.non_torch.tmp');
  fs.writeFileSync(tempReqFile, `${filteredRequirements.join(os.EOL)}${os.EOL}`, 'utf-8');
  try {
    await runCommand(
      uvBinary,
      ['pip', 'install', '--python', venvPython, '-r', tempReqFile],
      { env: setupEnv, logPrefix: '[setup] ' }
    );
  } finally {
    fs.rmSync(tempReqFile, { force: true });
  }
}

async function setupPythonEnvironmentWithUv(paths) {
  setStartupStatus('setup-check', 'Checking local Python environment...', 10);

  if (!fs.existsSync(paths.requirementsFile)) {
    throw new Error(`requirements.txt not found: ${paths.requirementsFile}`);
  }

  const gpuTarget = detectGpuTarget();
  console.log(`[setup] Detected hardware target: ${gpuTarget.displayName}`);
  setStartupStatus('setup-detect-hardware', `Detected ${gpuTarget.displayName}`, 18);

  const uvBinary = resolveUvBinaryPath(paths);
  const requirementsHash = sha256File(paths.requirementsFile);
  const existingMarker = readJsonFile(paths.setupMarkerPath);
  const markerCoreMatch = Boolean(
    existingMarker &&
    existingMarker.app_version === app.getVersion() &&
    existingMarker.requirements_hash === requirementsHash &&
    fs.existsSync(paths.venvPython)
  );
  const markerTargetMatch = markerCoreMatch && existingMarker.gpu_target === gpuTarget.id;

  if (markerTargetMatch) {
    console.log(`[setup] Existing Python environment is valid for ${gpuTarget.displayName}`);
    setStartupStatus('setup-ready', `Using existing ${gpuTarget.displayName} environment`, 35);
    return paths.venvPython;
  }

  if (markerCoreMatch) {
    const previousTarget = existingMarker.gpu_display || existingMarker.gpu_target || 'unknown target';
    console.log(`[setup] Hardware target changed (${previousTarget} -> ${gpuTarget.displayName}), refreshing runtime`);
    setStartupStatus(
      'setup-hardware-change',
      `Hardware changed (${previousTarget} -> ${gpuTarget.displayName}), refreshing runtime...`,
      22
    );
  } else {
    console.log('[setup] Initializing Python environment with bundled uv');
    setStartupStatus('setup-init', 'Initializing first-run Python setup...', 20);
  }

  ensureDirectory(paths.pythonEnvRoot);
  ensureDirectory(paths.pythonInstallDir);
  ensureDirectory(paths.uvCacheDir);
  ensureDirectory(paths.pipCacheDir);

  const setupEnv = getUvSetupEnv(paths);

  if (fs.existsSync(paths.venvDir)) {
    fs.rmSync(paths.venvDir, { recursive: true, force: true });
  }

  setStartupStatus('setup-install-python', 'Installing standalone Python runtime...', 35);
  await runCommand(
    uvBinary,
    ['python', 'install', '3.11', '--install-dir', paths.pythonInstallDir],
    { env: setupEnv, logPrefix: '[setup] ' }
  );

  const standalonePython = findStandalonePython(paths.pythonInstallDir);
  setStartupStatus('setup-create-venv', 'Creating virtual environment...', 50);
  await runCommand(
    uvBinary,
    ['venv', paths.venvDir, '--python', standalonePython],
    { env: setupEnv, logPrefix: '[setup] ' }
  );

  setStartupStatus('setup-install-deps', 'Installing Python dependencies...', 65);
  await installModelFrameworkDependencies(uvBinary, paths.venvPython, gpuTarget, setupEnv);
  await installNonTorchDependencies(
    uvBinary,
    paths.venvPython,
    paths.requirementsFile,
    paths.pythonEnvRoot,
    setupEnv
  );

  setStartupStatus('setup-verify', 'Verifying runtime environment...', 90);
  await runCommand(
    paths.venvPython,
    ['-c', getRuntimeVerifySnippet(gpuTarget)],
    { env: setupEnv, logPrefix: '[setup] ' }
  );

  const uvVersionResult = spawnSync(uvBinary, ['--version'], {
    windowsHide: true,
    encoding: 'utf-8'
  });
  const uvVersion = uvVersionResult.status === 0 ? uvVersionResult.stdout.trim() : 'unknown';

  writeJsonFile(paths.setupMarkerPath, {
    app_version: app.getVersion(),
    requirements_hash: requirementsHash,
    gpu_target: gpuTarget.id,
    gpu_display: gpuTarget.displayName,
    runtime_backend: gpuTarget.id === 'mlx' ? 'mlx' : 'torch',
    uv_version: uvVersion,
    python_executable: paths.venvPython,
    updated_at: formatLocalTimestamp()
  });
  console.log('[setup] Python environment setup complete');
  setStartupStatus('setup-complete', 'Python environment ready', 95);

  return paths.venvPython;
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1200,
    height: 800,
    webPreferences: {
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

function runStartupRetention(paths) {
  try {
    const retentionPolicy = loadRetentionPolicy();
    if (retentionPolicy.cleanupOnStartup) {
      setStartupStatus('cleanup', 'Applying cache retention policy...', 8);
      const cleanupReport = runRetentionCleanup(paths, retentionPolicy);
      console.log(`[cleanup] Removed ${cleanupReport.removedQueueRuns} queue runs`);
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

  // Packaged builds bootstrap a managed venv with bundled uv.
  if (app.isPackaged) {
    try {
      pythonExecutable = await setupPythonEnvironmentWithUv(paths);
    } catch (error) {
      error.stage = 'setup';
      throw error;
    }
  } else {
    setStartupStatus('dev-env', 'Using development Python environment', 20);
    // Development mode: prefer local venv and fall back to system Python.
    if (process.platform === 'win32') {
      const venvPython = path.join(__dirname, 'venv', 'Scripts', 'python.exe');
      pythonExecutable = fs.existsSync(venvPython) ? venvPython : 'python';
    } else {
      const venvPython = path.join(__dirname, 'venv', 'bin', 'python3');
      pythonExecutable = fs.existsSync(venvPython) ? venvPython : 'python3';
    }
  }

  console.log(`Using Python: ${pythonExecutable}`);
  const runtimeGpuTarget = detectGpuTarget();
  console.log(`[backend] Runtime hardware target: ${runtimeGpuTarget.displayName}`);

  ensureDirectory(paths.pythonEnvRoot);
  ensureDirectory(paths.dataRoot);
  ensureDirectory(paths.modelCacheDir);

  const linuxCudaAllocatorEnv = process.platform === 'linux'
    ? { PYTORCH_CUDA_ALLOC_CONF: process.env.PYTORCH_CUDA_ALLOC_CONF || 'expandable_segments:True' }
    : {};
  return {
    command: pythonExecutable,
    args: [paths.backendScript],
    env: {
      ...linuxCudaAllocatorEnv,
      PYTHONUNBUFFERED: '1',
      DEEPSEEK_OCR_GPU_TARGET: runtimeGpuTarget.id,
      TRANSFORMERS_CACHE: paths.modelCacheDir,
      PIP_CACHE_DIR: path.join(paths.pythonEnvRoot, 'pip-cache')
    },
    label: 'Python',
    isMock: false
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
    try {
      const response = await run.client.get('/health', { timeout: BACKEND_HEALTH_TIMEOUT_MS });
      verdict = evaluateHealth(response.data, run.instance);
    } catch (error) {
      // Not listening yet, or still importing its dependencies.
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
      setBackendState('error', {
        message: error.message,
        code: error.exitCode ?? null,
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

function showStartupError(error) {
  const detail = [error.message];
  if (error.stage === 'setup') {
    detail.push('', 'Ensure internet access is available for first-run dependency setup and try again.');
  } else if (error.stderrTail) {
    detail.push('', 'Last backend output:', error.stderrTail);
  }
  detail.push('', 'The app will remain open so you can review setup status.');
  const options = {
    type: 'error',
    title: 'Startup Error',
    message: 'Failed to start the OCR backend',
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
      '• diagnostics.json: app and system versions, startup and backend state, data folder locations, ' +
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
      version: app.getVersion(),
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

async function saveDocumentZip(markdownText) {
  const imagesDir = path.join(getAppPaths().outputsDir, 'images');
  const zip = new JSZip();
  const zipEntryDate = getZipEntryLocalDate();
  zip.file('output.md', markdownText || '', { date: zipEntryDate });

  const imageNames = parseMarkdownImageNames(markdownText || '');
  if (imageNames.length > 0) {
    const imageFolder = zip.folder('images');
    for (const imageName of imageNames) {
      const imagePath = path.join(imagesDir, imageName);
      if (fs.existsSync(imagePath) && fs.statSync(imagePath).isFile()) {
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

async function saveSearchablePdf({ sourcePdfPath, pageLabels }) {
  if (!sourcePdfPath || path.extname(sourcePdfPath).toLowerCase() !== '.pdf' || !fs.existsSync(sourcePdfPath)) {
    return { success: false, error: 'A source PDF is required for searchable export.' };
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
  formData.append('pdf', fs.readFileSync(sourcePdfPath), {
    filename: path.basename(sourcePdfPath),
    contentType: 'application/pdf'
  });
  if (Array.isArray(pageLabels)) {
    formData.append('page_labels_json', JSON.stringify(pageLabels));
  }

  const response = await getBackendClient().post('/searchable_pdf', formData, {
    headers: formData.getHeaders(),
    maxContentLength: Infinity,
    maxBodyLength: Infinity,
    responseType: 'arraybuffer',
    timeout: 0
  });

  fs.writeFileSync(saveResult.filePath, Buffer.from(response.data));
  return { success: true, filePath: saveResult.filePath };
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
  inputExtensions: Object.keys(INPUT_MIME_TYPES),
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
    return { success: false, error: error.message };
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

handleIpc('select-image', async () => {
  const result = await dialog.showOpenDialog(mainWindow, {
    properties: ['openFile'],
    filters: [
      { name: 'Images and PDFs', extensions: ['jpg', 'jpeg', 'png', 'gif', 'bmp', 'webp', 'pdf'] }
    ]
  });

  if (!result.canceled && result.filePaths.length > 0) {
    return { success: true, filePath: result.filePaths[0] };
  }
  return { success: false };
});

handleIpc('select-images', async () => {
  const result = await dialog.showOpenDialog(mainWindow, {
    properties: ['openFile', 'multiSelections'],
    filters: [
      { name: 'Images and PDFs', extensions: ['jpg', 'jpeg', 'png', 'gif', 'bmp', 'webp', 'pdf'] }
    ]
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
    const files = entries
      .filter((entry) => entry.isFile())
      .map((entry) => entry.name)
      .filter((name) => Object.prototype.hasOwnProperty.call(INPUT_MIME_TYPES, path.extname(name).toLowerCase()))
      .sort((a, b) => a.localeCompare(b))
      .map((name) => path.join(folderPath, name));
    return { success: true, filePaths: files };
  } catch (error) {
    return { success: false, error: error.message };
  }
});

// Opens the folder of the last queue run (as main recorded it from the
// backend's answer) or else the outputs folder; never a path from the renderer.
handleIpc('open-folder', async () => {
  try {
    const { outputsDir } = getAppPaths();
    const queueFolder = ipcGuard.getRecordedQueueFolder();
    let target = outputsDir;
    if (queueFolder) {
      try {
        // lstat: a folder that was replaced by a link is not followed.
        if (fs.lstatSync(queueFolder).isDirectory()) {
          target = queueFolder;
        }
      } catch (error) {
        // Removed since (e.g. by retention cleanup): open the outputs folder.
      }
    }
    if (target === outputsDir) {
      ensureDirectory(outputsDir);
    }
    const openError = await shell.openPath(target);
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
    rememberDocumentNames([imagePath]);
    const FormData = require('form-data');
    const formData = new FormData();

    // Read image file and append to form data
    const imageBuffer = fs.readFileSync(imagePath);
    formData.append('image', imageBuffer, {
      filename: path.basename(imagePath),
      contentType: getMimeTypeForFile(imagePath)
    });

    formData.append('prompt_type', promptType || 'document');
    formData.append('base_size', baseSize || 1024);
    formData.append('image_size', imageSize || 640);
    formData.append('crop_mode', cropMode ? 'true' : 'false');
    if (pdfPageRange) {
      formData.append('pdf_page_range', String(pdfPageRange));
    }

    const response = await getBackendClient().post('/ocr', formData, {
      headers: formData.getHeaders(),
      maxContentLength: Infinity,
      maxBodyLength: Infinity
    });

    return { success: true, data: response.data };
  } catch (error) {
    console.error('OCR Error:', error);
    return {
      success: false,
      error: error.response?.data?.message || error.message
    };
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
    rememberDocumentNames(filePaths);
    const FormData = require('form-data');
    const formData = new FormData();

    // Add all files to form data
    for (const filePath of filePaths) {
      const imageBuffer = fs.readFileSync(filePath);
      formData.append('files', imageBuffer, {
        filename: path.basename(filePath),
        contentType: getMimeTypeForFile(filePath)
      });
    }

    formData.append('prompt_type', promptType || 'document');
    formData.append('base_size', baseSize || 1024);
    formData.append('image_size', imageSize || 640);
    formData.append('crop_mode', cropMode ? 'true' : 'false');
    if (pdfPageRange) {
      formData.append('pdf_page_range', String(pdfPageRange));
    }

    const response = await getBackendClient().post('/queue/add', formData, {
      headers: formData.getHeaders(),
      maxContentLength: Infinity,
      maxBodyLength: Infinity
    });

    return { success: true, data: response.data };
  } catch (error) {
    console.error('Add to queue error:', error);
    return {
      success: false,
      error: error.response?.data?.message || error.message
    };
  }
});

handleIpc('get-queue-status', async () => {
  try {
    const response = await getBackendClient().get('/queue/status');
    return { success: true, data: response.data };
  } catch (error) {
    return { success: false, error: error.message };
  }
});

handleIpc('process-queue', async () => {
  try {
    const response = await getBackendClient().post('/queue/process', {}, {
      timeout: 0 // No timeout for queue processing
    });
    return { success: true, data: response.data };
  } catch (error) {
    console.error('Process queue error:', error);
    return {
      success: false,
      error: error.response?.data?.message || error.message
    };
  }
});

handleIpc('clear-queue', async () => {
  try {
    const response = await getBackendClient().post('/queue/clear');
    return { success: true, data: response.data };
  } catch (error) {
    return { success: false, error: error.message };
  }
});

handleIpc('remove-from-queue', async (event, itemId) => {
  try {
    const response = await getBackendClient().delete(`/queue/remove/${encodeURIComponent(String(itemId))}`);
    return { success: true, data: response.data };
  } catch (error) {
    return { success: false, error: error.message };
  }
});

handleIpc('pause-queue', async () => {
  try {
    const response = await getBackendClient().post('/queue/pause');
    return { success: true, data: response.data };
  } catch (error) {
    return {
      success: false,
      error: error.response?.data?.message || error.message
    };
  }
});

handleIpc('resume-queue', async () => {
  try {
    const response = await getBackendClient().post('/queue/resume');
    return { success: true, data: response.data };
  } catch (error) {
    return {
      success: false,
      error: error.response?.data?.message || error.message
    };
  }
});

handleIpc('cancel-queue', async () => {
  try {
    const response = await getBackendClient().post('/queue/cancel');
    return { success: true, data: response.data };
  } catch (error) {
    return {
      success: false,
      error: error.response?.data?.message || error.message
    };
  }
});

handleIpc('retry-failed-queue', async () => {
  try {
    const response = await getBackendClient().post('/queue/retry_failed');
    return { success: true, data: response.data };
  } catch (error) {
    return {
      success: false,
      error: error.response?.data?.message || error.message
    };
  }
});

handleIpc('run-preflight-check', async () => {
  try {
    const paths = getAppPaths();
    const report = buildPreflightReport(paths);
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
    return { success: false, error: error.response?.data?.message || error.message };
  }
});

handleIpc('get-retention-policy', async () => {
  try {
    return { success: true, data: loadRetentionPolicy() };
  } catch (error) {
    return { success: false, error: error.message };
  }
});

handleIpc('update-retention-policy', async (event, policy) => {
  try {
    const savedPolicy = saveRetentionPolicy(policy || {});
    return { success: true, data: savedPolicy };
  } catch (error) {
    return { success: false, error: error.message };
  }
});

handleIpc('apply-retention-cleanup', async () => {
  try {
    const paths = getAppPaths();
    const policy = loadRetentionPolicy();
    const report = runRetentionCleanup(paths, policy);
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
  const run = backendRun;
  if (run) {
    void stopBackendProcess(run);
    removeDiscoveryFile(run.instance);
  }
});
