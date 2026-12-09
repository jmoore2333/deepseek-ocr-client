'use strict';

// Location of the app's bulk data (Python runtime, model cache, OCR outputs)
// and the one-time move of that data out of Electron's userData folder.
//
// Up to 2.0.x the app kept models and outputs in <userData>/cache. On
// case-insensitive file systems (default macOS APFS, NTFS) that is the same
// folder as Chromium's <userData>/Cache, and Chromium 120 deletes every sibling
// of Cache/Cache_Data whenever it creates the default network context, so each
// launch wiped the downloaded model and all results. The data now lives under a
// separate data root, and Chromium's session data moves to <userData>/electron-session.

const fs = require('fs');
const os = require('os');
const path = require('path');

const DATA_DIR_ENV_VAR = 'DEEPSEEK_OCR_DATA_DIR';
const DATA_DIR_NAME = 'deepseek-ocr-client';
const DARWIN_DATA_DIR_NAME = 'ocr-data';
const SESSION_DATA_DIR_NAME = 'electron-session';
const MIGRATION_RECORD_FILE = '.data-root-migrated.json';
const MIGRATION_RECORD_SCHEMA = 1;
const PYTHON_ENV_SETUP_MARKER = '.setup-complete.json';
const COPY_STAGING_SUFFIX = '.migrating';

// Windows virus scanners and indexers briefly lock freshly touched files, which
// makes directory renames fail with EPERM/EACCES/EBUSY; retry those a few times.
// The budget caps the total wait per run, because this blocks app startup.
const TRANSIENT_RENAME_ERRORS = new Set(['EPERM', 'EACCES', 'EBUSY']);
const RENAME_RETRY_DELAYS_MS = [100, 200, 400, 800];
const RENAME_RETRY_BUDGET_MS = 3000;

const CHANGE_ACTIONS = new Set(['created', 'moved', 'copied', 'merged', 'removed', 'failed']);

function pathApiFor(platform) {
  return platform === 'win32' ? path.win32 : path.posix;
}

function absoluteOrNull(pathApi, value) {
  return typeof value === 'string' && value && pathApi.isAbsolute(value) ? value : null;
}

function readDataDirOverride(env) {
  const value = env[DATA_DIR_ENV_VAR];
  return typeof value === 'string' ? value.trim() : '';
}

/**
 * Resolve the data root for bulk, rebuildable data.
 *
 * 1. DEEPSEEK_OCR_DATA_DIR (resolved to an absolute path)
 * 2. macOS:   <userData>/ocr-data
 * 3. Windows: %LOCALAPPDATA%\deepseek-ocr-client (non-roaming)
 * 4. other:   ${XDG_DATA_HOME:-~/.local/share}/deepseek-ocr-client
 */
function resolveDataRoot({
  userDataPath,
  env = process.env,
  platform = process.platform,
  homeDir = os.homedir()
}) {
  const pathApi = pathApiFor(platform);
  const override = readDataDirOverride(env);
  if (override) {
    return pathApi.resolve(override);
  }
  if (platform === 'darwin') {
    return pathApi.join(userDataPath, DARWIN_DATA_DIR_NAME);
  }
  if (platform === 'win32') {
    const localAppData = absoluteOrNull(pathApi, env.LOCALAPPDATA) || pathApi.join(homeDir, 'AppData', 'Local');
    return pathApi.join(localAppData, DATA_DIR_NAME);
  }
  // The XDG spec says relative values must be ignored.
  const xdgDataHome = absoluteOrNull(pathApi, env.XDG_DATA_HOME) || pathApi.join(homeDir, '.local', 'share');
  return pathApi.join(xdgDataHome, DATA_DIR_NAME);
}

function getDataLayout(dataRoot) {
  return {
    pythonEnvRoot: path.join(dataRoot, 'python_env'),
    modelCacheDir: path.join(dataRoot, 'models'),
    outputsDir: path.join(dataRoot, 'outputs'),
    tmpDir: path.join(dataRoot, 'tmp')
  };
}

function isPathInside(childPath, parentPath, platform = process.platform) {
  const pathApi = pathApiFor(platform);
  const caseInsensitive = platform === 'win32' || platform === 'darwin';
  const normalize = (value) => {
    const resolved = pathApi.resolve(value);
    return caseInsensitive ? resolved.toLowerCase() : resolved;
  };
  const relative = pathApi.relative(normalize(parentPath), normalize(childPath));
  return relative === '' ||
    (relative !== '..' && !relative.startsWith(`..${pathApi.sep}`) && !pathApi.isAbsolute(relative));
}

/**
 * Fail-safe for test runs: the mock backend is only used by automated tests,
 * which must never read or write the real profile or the real data root.
 * Returns an error message when the run is not isolated, otherwise null.
 */
function getMockModeIsolationError({
  env = process.env,
  hasUserDataDirSwitch,
  userDataPath,
  dataRoot,
  platform = process.platform
}) {
  if (env.DEEPSEEK_MOCK_BACKEND !== '1') {
    return null;
  }
  if (!hasUserDataDirSwitch) {
    return 'DEEPSEEK_MOCK_BACKEND=1 requires --user-data-dir=<temporary directory>; ' +
      'refusing to run against the real profile.';
  }
  if (!readDataDirOverride(env) && !isPathInside(dataRoot, userDataPath, platform)) {
    return `DEEPSEEK_MOCK_BACKEND=1 requires ${DATA_DIR_ENV_VAR}=<temporary directory> on this platform; ` +
      `the default data root (${dataRoot}) is outside the --user-data-dir profile.`;
  }
  return null;
}

// Unreadable or impossible paths (EACCES, ENOTDIR) count as absent: there is
// nothing to move there, and any later operation reports its own error.
function lstatOrNull(targetPath) {
  try {
    return fs.lstatSync(targetPath, { throwIfNoEntry: false }) || null;
  } catch (error) {
    return null;
  }
}

function isSameEntry(firstPath, secondPath) {
  try {
    const first = fs.statSync(firstPath, { bigint: true });
    const second = fs.statSync(secondPath, { bigint: true });
    // Some file systems (FAT/exFAT) report inode 0 for everything.
    return first.ino !== 0n && first.dev === second.dev && first.ino === second.ino;
  } catch (error) {
    return false;
  }
}

function sleepSync(milliseconds) {
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, milliseconds);
}

function renameWithRetry(fromPath, toPath, context) {
  for (let attempt = 0; ; attempt += 1) {
    try {
      context.ops.renameSync(fromPath, toPath);
      return;
    } catch (error) {
      const delay = RENAME_RETRY_DELAYS_MS[attempt];
      const retryable = context.platform === 'win32' &&
        TRANSIENT_RENAME_ERRORS.has(error.code) &&
        delay !== undefined &&
        delay <= context.retryBudgetMs;
      if (!retryable) {
        throw error;
      }
      context.retryBudgetMs -= delay;
      sleepSync(delay);
    }
  }
}

function symlinkTypeFor(sourcePath, platform) {
  if (platform !== 'win32') {
    return undefined;
  }
  try {
    return fs.statSync(sourcePath).isDirectory() ? 'dir' : 'file';
  } catch (error) {
    return 'file';
  }
}

// Recursive copy that keeps symlinks verbatim (the Hugging Face cache links
// snapshots to blobs with relative links) and preserves timestamps (retention
// orders queue runs by modification time).
function copyTreeSync(sourcePath, targetPath, context) {
  const stat = fs.lstatSync(sourcePath);
  if (stat.isSymbolicLink()) {
    fs.symlinkSync(fs.readlinkSync(sourcePath), targetPath, symlinkTypeFor(sourcePath, context.platform));
    return;
  }
  if (stat.isDirectory()) {
    fs.mkdirSync(targetPath);
    for (const name of fs.readdirSync(sourcePath)) {
      copyTreeSync(path.join(sourcePath, name), path.join(targetPath, name), context);
    }
  } else if (stat.isFile()) {
    context.ops.copyFileSync(sourcePath, targetPath, fs.constants.COPYFILE_EXCL);
  } else {
    // Sockets, FIFOs and devices are never part of the app's data.
    return;
  }
  fs.utimesSync(targetPath, stat.atime, stat.mtime);
}

// Cross-volume move: copy into a staging folder next to the target, rename it
// into place, and only then delete the source. An interrupted copy leaves the
// source untouched and is redone on the next launch.
function copyThenRemove(sourcePath, targetPath, context) {
  const stagingPath = `${targetPath}${COPY_STAGING_SUFFIX}`;
  fs.rmSync(stagingPath, { recursive: true, force: true });
  try {
    copyTreeSync(sourcePath, stagingPath, context);
    renameWithRetry(stagingPath, targetPath, context);
  } catch (error) {
    try {
      fs.rmSync(stagingPath, { recursive: true, force: true });
    } catch (cleanupError) {
      // Keep the original error; the stale staging folder is replaced next time.
    }
    throw error;
  }
  try {
    fs.rmSync(sourcePath, { recursive: true, force: true });
    return null;
  } catch (error) {
    return `copied, but the legacy copy could not be fully removed: ${error.message}`;
  }
}

function moveEntry(sourcePath, targetPath, migration, context) {
  try {
    renameWithRetry(sourcePath, targetPath, context);
    return { action: 'moved', warning: null };
  } catch (error) {
    if (error.code !== 'EXDEV' || !migration.copyAcrossVolumes) {
      throw error;
    }
  }
  return { action: 'copied', warning: copyThenRemove(sourcePath, targetPath, context) };
}

// The target already exists (an interrupted earlier migration, or an older app
// version ran again): move what is missing there, never overwrite anything.
function mergeIntoExisting(migration, context) {
  const moved = [];
  const conflicts = [];
  const errors = [];
  for (const name of fs.readdirSync(migration.from)) {
    const sourcePath = path.join(migration.from, name);
    const targetPath = path.join(migration.to, name);
    if (lstatOrNull(targetPath)) {
      conflicts.push(name);
      continue;
    }
    try {
      const result = moveEntry(sourcePath, targetPath, migration, context);
      moved.push(name);
      if (result.warning) {
        errors.push(`${name}: ${result.warning}`);
      }
    } catch (error) {
      errors.push(`${name}: ${error.message}`);
    }
  }
  try {
    fs.rmdirSync(migration.from);
  } catch (error) {
    // Still holds conflicting or unmovable entries; they stay where they are.
  }

  const step = { action: moved.length > 0 ? 'merged' : 'kept', moved, conflicts };
  if (moved.length === 0) {
    step.reason = 'target already exists';
  }
  if (errors.length > 0) {
    step.errors = errors;
  }
  return step;
}

function invalidatePythonEnvSetup(pythonEnvRoot) {
  // A virtual environment stores absolute paths to its interpreter, so a moved
  // one is broken; dropping the marker makes setup rebuild it from the moved
  // interpreter and uv cache instead of trusting it.
  try {
    fs.rmSync(path.join(pythonEnvRoot, PYTHON_ENV_SETUP_MARKER), { force: true });
    return 'setup marker removed; the virtual environment is rebuilt on next setup';
  } catch (error) {
    return `could not remove the setup marker: ${error.message}`;
  }
}

function migrateLegacyDirectory(migration, context) {
  if (!lstatOrNull(migration.from)) {
    return { action: 'absent' };
  }
  if (isSameEntry(migration.from, migration.to)) {
    return { action: 'kept', reason: 'already at the data root' };
  }
  if (lstatOrNull(migration.to)) {
    if (!migration.mergeIntoExisting) {
      return { action: 'kept', reason: 'target already exists' };
    }
    return mergeIntoExisting(migration, context);
  }

  fs.mkdirSync(path.dirname(migration.to), { recursive: true });
  let result;
  try {
    result = moveEntry(migration.from, migration.to, migration, context);
  } catch (error) {
    if (error.code === 'EXDEV' && !migration.copyAcrossVolumes) {
      return { action: 'kept', reason: 'on a different volume; it is rebuilt at the data root' };
    }
    throw error;
  }
  const step = { action: result.action };
  if (result.warning) {
    step.errors = [result.warning];
  }
  if (migration.invalidateSetupMarker) {
    step.detail = invalidatePythonEnvSetup(migration.to);
  }
  return step;
}

function getLegacyMigrations(userDataPath, dataRoot) {
  const layout = getDataLayout(dataRoot);
  return [
    {
      item: 'models',
      from: path.join(userDataPath, 'cache', 'models'),
      to: layout.modelCacheDir,
      copyAcrossVolumes: true,
      mergeIntoExisting: true
    },
    {
      item: 'outputs',
      from: path.join(userDataPath, 'cache', 'outputs'),
      to: layout.outputsDir,
      copyAcrossVolumes: true,
      mergeIntoExisting: true
    },
    {
      // Rename only: across volumes it is cheaper and safer to rebuild.
      item: 'python_env',
      from: path.join(userDataPath, 'python_env'),
      to: layout.pythonEnvRoot,
      copyAcrossVolumes: false,
      mergeIntoExisting: false,
      invalidateSetupMarker: true
    }
  ];
}

function runStep(base, operation) {
  try {
    return { ...base, ...operation() };
  } catch (error) {
    return { ...base, action: 'failed', error: error.message };
  }
}

function prepareDataRoot(dataRoot) {
  return runStep({ item: 'data-root', path: dataRoot }, () => {
    if (lstatOrNull(dataRoot)) {
      return { action: 'exists' };
    }
    // The data root holds copies of the user's documents and every result:
    // owner-only (POSIX; Windows ignores the mode). Its parents keep the defaults.
    fs.mkdirSync(path.dirname(dataRoot), { recursive: true });
    fs.mkdirSync(dataRoot, { mode: 0o700 });
    return { action: 'created' };
  });
}

// The pre-2.1 HTTP cache holds rendered document pages. Chromium no longer
// manages it once sessionData has moved, so nothing else would ever delete it.
function removeLegacyChromiumCache(userDataPath, dataRoot, platform) {
  const cacheDataPath = path.join(userDataPath, 'Cache', 'Cache_Data');
  return runStep({ item: 'legacy-chromium-cache', path: cacheDataPath }, () => {
    if (!lstatOrNull(cacheDataPath)) {
      return { action: 'absent' };
    }
    if (isPathInside(dataRoot, cacheDataPath, platform)) {
      return { action: 'kept', reason: 'contains the data root' };
    }
    fs.rmSync(cacheDataPath, { recursive: true, force: true });
    return { action: 'removed' };
  });
}

// userData/cache (app, legacy) and userData/Cache (Chromium, legacy) are the
// same folder on case-insensitive file systems. Remove them only when empty.
function removeEmptyLegacyCacheDirs(userDataPath) {
  const appCacheDir = path.join(userDataPath, 'cache');
  const chromiumCacheDir = path.join(userDataPath, 'Cache');
  const candidates = isSameEntry(appCacheDir, chromiumCacheDir)
    ? [appCacheDir]
    : [appCacheDir, chromiumCacheDir];

  return candidates
    .filter((dirPath) => lstatOrNull(dirPath))
    .map((dirPath) => runStep({ item: 'legacy-cache-dir', path: dirPath }, () => {
      try {
        fs.rmdirSync(dirPath);
        return { action: 'removed' };
      } catch (error) {
        if (error.code === 'ENOTEMPTY' || error.code === 'EEXIST') {
          return { action: 'kept', reason: 'not empty' };
        }
        throw error;
      }
    }));
}

function describeStep(step) {
  const location = step.from ? `${step.from} -> ${step.to}` : step.path;
  const parts = [`${step.item}: ${step.action} (${location})`];
  if (step.reason) parts.push(step.reason);
  if (step.detail) parts.push(step.detail);
  if (step.moved && step.moved.length > 0) parts.push(`moved: ${step.moved.join(', ')}`);
  if (step.conflicts && step.conflicts.length > 0) parts.push(`left in place (already at target): ${step.conflicts.join(', ')}`);
  if (step.error) parts.push(step.error);
  if (step.errors) parts.push(step.errors.join('; '));
  return parts.join('; ');
}

function writeMigrationRecord(recordPath, record) {
  fs.mkdirSync(path.dirname(recordPath), { recursive: true });
  const tempPath = `${recordPath}.tmp`;
  fs.writeFileSync(tempPath, `${JSON.stringify(record, null, 2)}\n`, 'utf-8');
  fs.renameSync(tempPath, recordPath);
}

/**
 * Move pre-2.1 data from userData into the data root and delete the orphaned
 * legacy Chromium HTTP cache. Synchronous and idempotent: safe to run on every
 * launch, never deletes a legacy folder before its contents are moved, and
 * never throws (failures are recorded, logged and retried on the next launch).
 *
 * Writes <userData>/.data-root-migrated.json when something changed or failed.
 * `fsOps` and `platform` exist for tests.
 */
function migrateLegacyData({
  userDataPath,
  dataRoot,
  log = () => {},
  now = () => new Date(),
  platform = process.platform,
  fsOps = {}
}) {
  const context = {
    platform,
    ops: { renameSync: fs.renameSync, copyFileSync: fs.copyFileSync, ...fsOps },
    retryBudgetMs: RENAME_RETRY_BUDGET_MS
  };

  const steps = [prepareDataRoot(dataRoot)];
  for (const migration of getLegacyMigrations(userDataPath, dataRoot)) {
    const base = { item: migration.item, from: migration.from, to: migration.to };
    steps.push(runStep(base, () => migrateLegacyDirectory(migration, context)));
  }
  steps.push(removeLegacyChromiumCache(userDataPath, dataRoot, platform));
  steps.push(...removeEmptyLegacyCacheDirs(userDataPath));

  log('info', `Data root: ${dataRoot}`);
  for (const step of steps) {
    if (step.action === 'absent' || step.action === 'exists') {
      continue;
    }
    const failed = step.action === 'failed' || Boolean(step.errors);
    log(failed ? 'warn' : 'info', describeStep(step));
  }

  const record = {
    schema: MIGRATION_RECORD_SCHEMA,
    from: userDataPath,
    to: dataRoot,
    at: now().toISOString(),
    steps
  };
  const recordPath = path.join(userDataPath, MIGRATION_RECORD_FILE);
  if (steps.some((step) => CHANGE_ACTIONS.has(step.action) || step.errors) || !lstatOrNull(recordPath)) {
    try {
      writeMigrationRecord(recordPath, record);
    } catch (error) {
      log('warn', `Could not write ${recordPath}: ${error.message}`);
    }
  }
  return record;
}

module.exports = {
  DATA_DIR_ENV_VAR,
  MIGRATION_RECORD_FILE,
  PYTHON_ENV_SETUP_MARKER,
  SESSION_DATA_DIR_NAME,
  getDataLayout,
  getMockModeIsolationError,
  isPathInside,
  migrateLegacyData,
  resolveDataRoot
};
