'use strict';

// File-system side of the managed Python runtime under <dataRoot>/python_env:
//   python/      standalone CPython installs made by `uv python install`
//   venv/        the runtime the backend runs from
//   venv.new/    a replacement being built; it becomes venv/ only after it
//                verified, so a failed or cancelled rebuild never costs the
//                working runtime
//   uv-cache/, pip-cache/

const fs = require('fs');
const path = require('path');
const { isPathInside } = require('./data-root');
const { normalizePackageName } = require('./runtime-manifest');

const STAGING_SUFFIX = '.new';
const BACKUP_SUFFIX = '.old';
const SETUP_LOCK_FILE = '.setup.lock';
const SETUP_LOCK_STALE_MS = 5 * 60 * 1000;
// What a pre-2.1 <userData>/python_env may contain; anything else means the
// folder is not (only) ours, and it is left alone.
const LEGACY_PYTHON_ENV_ENTRIES = new Set([
  'venv', 'venv.new', 'venv.old', 'python', 'uv-cache', 'pip-cache',
  '.setup-complete.json', '.requirements.non_torch.tmp', '.DS_Store', SETUP_LOCK_FILE
]);

function lstatOrNull(targetPath) {
  try {
    return fs.lstatSync(targetPath, { throwIfNoEntry: false }) || null;
  } catch (error) {
    return null;
  }
}

/**
 * The interpreter of the pinned standalone CPython (e.g. 3.11.18) under
 * `pythonInstallDir`. Selects the exact version's directory (never a newer or
 * older patch, and never uv's `cpython-3.11-...` minor-version link).
 */
function findStandalonePython(pythonInstallDir, version, { platform = process.platform, fsApi = fs } = {}) {
  let entries;
  try {
    entries = fsApi.readdirSync(pythonInstallDir, { withFileTypes: true });
  } catch (error) {
    throw new Error(`Python install directory not found: ${pythonInstallDir}`);
  }
  const prefix = `cpython-${version}-`;
  const candidates = entries
    .filter((entry) => entry.isDirectory() && entry.name.startsWith(prefix))
    .map((entry) => entry.name)
    .sort();
  for (const name of candidates) {
    const root = path.join(pythonInstallDir, name);
    const binaries = platform === 'win32'
      ? [path.join(root, 'python.exe')]
      : [path.join(root, 'bin', 'python3'), path.join(root, 'bin', 'python')];
    const found = binaries.find((binary) => fsApi.existsSync(binary));
    if (found) {
      return found;
    }
  }
  throw new Error(`Python ${version} is not installed under ${pythonInstallDir}`);
}

/**
 * Finish or undo a swap that was interrupted (crash, power loss) between
 * moving venv/ aside and moving venv.new/ into place: put the old venv back.
 */
function recoverInterruptedSwap(venvDir, { log = () => {} } = {}) {
  const backupDir = `${venvDir}${BACKUP_SUFFIX}`;
  if (!lstatOrNull(backupDir)) {
    return 'none';
  }
  if (!lstatOrNull(venvDir)) {
    fs.renameSync(backupDir, venvDir);
    log('info', `Restored ${venvDir} from an interrupted update`);
    return 'restored';
  }
  fs.rmSync(backupDir, { recursive: true, force: true });
  log('info', `Removed the leftover ${backupDir}`);
  return 'removed-backup';
}

// Windows: antivirus scanners, indexers and a running python.exe hold files
// in a freshly written or used venv, so a directory rename fails with
// EPERM/EACCES/EBUSY for a moment; retry those briefly before giving up.
const TRANSIENT_RENAME_ERRORS = new Set(['EPERM', 'EACCES', 'EBUSY']);
const RENAME_RETRY_DELAYS_MS = [100, 200, 400, 800, 1600];

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function renameWithRetry(fromPath, toPath, { platform, renameSync, retryDelaysMs }) {
  for (let attempt = 0; ; attempt += 1) {
    try {
      renameSync(fromPath, toPath);
      return;
    } catch (error) {
      const wait = retryDelaysMs[attempt];
      if (platform !== 'win32' || !TRANSIENT_RENAME_ERRORS.has(error.code) || wait === undefined) {
        throw error;
      }
      await delay(wait);
    }
  }
}

/** The setup error for a venv that cannot be moved (files in use). */
function venvInUseError(venvDir, cause) {
  const error = new Error(`The Python environment ${venvDir} could not be replaced: ${cause.message}`);
  error.code = 'venv_in_use';
  error.stage = 'setup';
  error.hint = 'Another program is using files in it (for example an MCP client or a terminal started from ' +
    'it, or an antivirus scan). Close those programs, then choose Retry.';
  error.cause = cause;
  return error;
}

function removeTreeQuietly(targetPath, log) {
  try {
    fs.rmSync(targetPath, { recursive: true, force: true });
  } catch (error) {
    log('warn', `Could not remove ${targetPath}: ${error.message}`);
  }
}

/**
 * Build a replacement venv in <venvDir>.new, verify it, and only then swap it
 * in. Any failure (or cancellation) before the swap leaves venvDir untouched,
 * and so does a swap that cannot move venvDir aside (error code
 * 'venv_in_use'; the verified copy is removed, a retry rebuilds it from the
 * uv cache).
 *   build(stagingDir)  creates and populates the venv
 *   verify(stagingDir) throws if the venv is not usable; resolves its report
 * Resolves the verify() result.
 */
async function buildVenvWithSwap({
  venvDir,
  build,
  verify,
  log = () => {},
  platform = process.platform,
  renameSync = fs.renameSync,
  retryDelaysMs = RENAME_RETRY_DELAYS_MS
}) {
  const stagingDir = `${venvDir}${STAGING_SUFFIX}`;
  const backupDir = `${venvDir}${BACKUP_SUFFIX}`;
  const rename = (from, to) => renameWithRetry(from, to, { platform, renameSync, retryDelaysMs });
  fs.rmSync(stagingDir, { recursive: true, force: true });
  let report;
  try {
    await build(stagingDir);
    report = await verify(stagingDir);
  } catch (error) {
    removeTreeQuietly(stagingDir, log);
    throw error;
  }

  const hadVenv = Boolean(lstatOrNull(venvDir));
  if (hadVenv) {
    try {
      fs.rmSync(backupDir, { recursive: true, force: true });
      await rename(venvDir, backupDir);
    } catch (error) {
      removeTreeQuietly(stagingDir, log);
      throw venvInUseError(venvDir, error);
    }
  }
  try {
    await rename(stagingDir, venvDir);
  } catch (error) {
    if (hadVenv) {
      try {
        await rename(backupDir, venvDir);
      } catch (restoreError) {
        // recoverInterruptedSwap puts it back on the next setup run.
        log('error', `Could not restore ${venvDir}: ${restoreError.message}`);
      }
    }
    removeTreeQuietly(stagingDir, log);
    throw venvInUseError(venvDir, error);
  }
  if (hadVenv) {
    try {
      fs.rmSync(backupDir, { recursive: true, force: true });
    } catch (error) {
      // The next setup run removes it (recoverInterruptedSwap).
      log('warn', `Could not remove the previous environment ${backupDir}: ${error.message}`);
    }
  }
  return report;
}

/**
 * Versions of the distributions installed in a venv, read from the
 * `<name>-<version>.dist-info` folders in site-packages (no interpreter
 * needed), keyed by normalized name; null if site-packages cannot be read.
 */
function readInstalledVersions(venvDir, { platform = process.platform } = {}) {
  let sitePackagesDirs;
  try {
    sitePackagesDirs = platform === 'win32'
      ? [path.join(venvDir, 'Lib', 'site-packages')]
      : fs.readdirSync(path.join(venvDir, 'lib'))
        .filter((name) => name.startsWith('python'))
        .map((name) => path.join(venvDir, 'lib', name, 'site-packages'));
  } catch (error) {
    return null;
  }
  const versions = new Map();
  let readable = false;
  for (const dir of sitePackagesDirs) {
    let entries;
    try {
      entries = fs.readdirSync(dir);
    } catch (error) {
      continue;
    }
    readable = true;
    for (const entry of entries) {
      const match = /^(.+)-([^-]+)\.dist-info$/.exec(entry);
      if (match) {
        versions.set(normalizePackageName(match[1]), match[2]);
      }
    }
  }
  return readable ? versions : null;
}

/** The `home` directory recorded in a venv's pyvenv.cfg, or null. */
function readVenvHome(venvDir) {
  try {
    const text = fs.readFileSync(path.join(venvDir, 'pyvenv.cfg'), 'utf-8');
    const match = /^\s*home\s*=\s*(.+?)\s*$/m.exec(text);
    return match ? match[1] : null;
  } catch (error) {
    return null;
  }
}

/**
 * After a successful setup: remove standalone CPython installs other than the
 * pinned version (2.0.x installed 3.11.x and never upgraded it), unless the
 * active venv still points into one. Returns the removed directory names.
 */
function removeStalePythonInstalls({ pythonInstallDir, keepVersion, venvDir, platform = process.platform, log = () => {} }) {
  let entries;
  try {
    entries = fs.readdirSync(pythonInstallDir, { withFileTypes: true });
  } catch (error) {
    return [];
  }
  const venvHome = readVenvHome(venvDir);
  const removed = [];
  for (const entry of entries) {
    const match = /^cpython-(\d+\.\d+\.\d+)[a-z0-9]*-/.exec(entry.name);
    if (!match || match[1] === keepVersion || !entry.isDirectory()) {
      continue;
    }
    const installRoot = path.join(pythonInstallDir, entry.name);
    if (venvHome && isPathInside(venvHome, installRoot, platform)) {
      continue;
    }
    try {
      fs.rmSync(installRoot, { recursive: true, force: true });
      removed.push(entry.name);
    } catch (error) {
      log('warn', `Could not remove the old Python install ${installRoot}: ${error.message}`);
    }
  }
  return removed;
}

function sameEntry(firstPath, secondPath) {
  try {
    const first = fs.statSync(firstPath, { bigint: true });
    const second = fs.statSync(secondPath, { bigint: true });
    return first.ino !== 0n && first.dev === second.dev && first.ino === second.ino;
  } catch (error) {
    return false;
  }
}

/**
 * Remove a pre-2.1 <userData>/python_env that the data-root migration could
 * not move (another volume, or the target already existed). Only called after
 * the runtime under the data root verified. Never touches a folder that
 * overlaps the data root or holds anything a runtime folder would not.
 * Returns { action: 'absent'|'kept'|'removed', reason? }.
 */
function removeLegacyPythonEnv({ legacyRoot, pythonEnvRoot, dataRoot, platform = process.platform }) {
  const stat = lstatOrNull(legacyRoot);
  if (!stat) {
    return { action: 'absent' };
  }
  if (!stat.isDirectory() || stat.isSymbolicLink()) {
    return { action: 'kept', reason: 'not a plain directory' };
  }
  if (
    sameEntry(legacyRoot, pythonEnvRoot) ||
    isPathInside(pythonEnvRoot, legacyRoot, platform) ||
    isPathInside(legacyRoot, pythonEnvRoot, platform) ||
    isPathInside(dataRoot, legacyRoot, platform) ||
    isPathInside(legacyRoot, dataRoot, platform)
  ) {
    return { action: 'kept', reason: 'overlaps the data root' };
  }
  const unexpected = fs.readdirSync(legacyRoot).filter((name) => !LEGACY_PYTHON_ENV_ENTRIES.has(name));
  if (unexpected.length > 0) {
    return { action: 'kept', reason: `contains unexpected entries: ${unexpected.slice(0, 5).join(', ')}` };
  }
  fs.rmSync(legacyRoot, { recursive: true, force: true });
  return { action: 'removed' };
}

function isProcessAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) {
    return false;
  }
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return error.code === 'EPERM';
  }
}

/**
 * Exclusive lock on setup for one python_env, so two app instances sharing a
 * data root (a custom DEEPSEEK_OCR_DATA_DIR used by two profiles) never
 * rebuild the same venv at once. The holder refreshes the lock's mtime while
 * it works; a lock whose process is gone, or that was not refreshed for
 * SETUP_LOCK_STALE_MS (a reused pid after a crash or reboot), is taken over.
 * Returns { release, refresh }; throws code 'setup_locked' when another live
 * process holds it.
 */
function acquireSetupLock(pythonEnvRoot, { pid = process.pid, now = () => new Date() } = {}) {
  const lockPath = path.join(pythonEnvRoot, SETUP_LOCK_FILE);
  fs.mkdirSync(pythonEnvRoot, { recursive: true });
  const ownsLock = () => {
    try {
      return JSON.parse(fs.readFileSync(lockPath, 'utf-8')).pid === pid;
    } catch (error) {
      return false;
    }
  };
  for (let attempt = 0; attempt < 2; attempt += 1) {
    try {
      const fd = fs.openSync(lockPath, 'wx');
      fs.writeSync(fd, JSON.stringify({ pid, started_at: now().toISOString() }));
      fs.closeSync(fd);
      return {
        refresh() {
          if (ownsLock()) {
            const time = now();
            fs.utimesSync(lockPath, time, time);
          }
        },
        release() {
          if (ownsLock()) {
            fs.rmSync(lockPath, { force: true });
          }
        }
      };
    } catch (error) {
      if (error.code !== 'EEXIST') {
        throw error;
      }
      let holder = null;
      let fresh = false;
      try {
        holder = JSON.parse(fs.readFileSync(lockPath, 'utf-8'));
        fresh = now().getTime() - fs.statSync(lockPath).mtimeMs < SETUP_LOCK_STALE_MS;
      } catch (readError) {
        holder = null;
      }
      if (holder && holder.pid !== pid && fresh && isProcessAlive(holder.pid)) {
        const lockError = new Error(
          `Another DeepSeek OCR process (pid ${holder.pid}) is setting up the Python runtime in ${pythonEnvRoot}. ` +
          'Wait for it to finish, then retry.'
        );
        lockError.code = 'setup_locked';
        throw lockError;
      }
      fs.rmSync(lockPath, { force: true });
    }
  }
  throw new Error(`Could not lock ${lockPath}`);
}

module.exports = {
  BACKUP_SUFFIX,
  SETUP_LOCK_FILE,
  SETUP_LOCK_STALE_MS,
  STAGING_SUFFIX,
  acquireSetupLock,
  buildVenvWithSwap,
  findStandalonePython,
  readInstalledVersions,
  readVenvHome,
  recoverInterruptedSwap,
  removeLegacyPythonEnv,
  removeStalePythonInstalls
};
