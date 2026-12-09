'use strict';

// Which source the running app was built from, for the diagnostics export and
// the About panel: { version, gitCommit, gitDirty }.
//
// - Packaged builds read <resources>/build-info.json, which scripts/after-pack.js
//   writes at build time. A file written for another version is ignored, and
//   the gitCommit/gitDirty that scripts/dist.js embeds in the packaged
//   package.json are the fallback.
// - Development runs ask git about the checkout the app runs from: HEAD, and
//   whether the working tree has uncommitted or untracked files. Packaged
//   builds never run git.
// gitCommit and gitDirty are null whenever they cannot be known (no git, not a
// checkout, no build record). Nothing here throws.

const { execFile } = require('child_process');
const fs = require('fs');
const path = require('path');

const BUILD_INFO_FILE = 'build-info.json';
const BUILD_INFO_SCHEMA = 1;
// A full object name: SHA-1 (40 hex digits) or SHA-256 (64).
const GIT_COMMIT_PATTERN = /^(?:[0-9a-f]{40}|[0-9a-f]{64})$/;
const GIT_TIMEOUT_MS = 5000;
const SHORT_COMMIT_LENGTH = 7;

function normalizeCommit(value) {
  return typeof value === 'string' && GIT_COMMIT_PATTERN.test(value) ? value : null;
}

// electron-builder's -c.extraMetadata turns "true"/"false" into booleans; accept both.
function normalizeDirty(value) {
  if (value === true || value === 'true') return true;
  if (value === false || value === 'false') return false;
  return null;
}

/** The record scripts/after-pack.js writes into the packaged app. */
function createBuildInfo({ version, gitCommit, gitDirty }) {
  const commit = normalizeCommit(gitCommit);
  return {
    schema: BUILD_INFO_SCHEMA,
    version: String(version),
    gitCommit: commit,
    // Without a commit, "clean" or "dirty" would describe nothing.
    gitDirty: commit ? normalizeDirty(gitDirty) : null
  };
}

/**
 * { gitCommit, gitDirty } from the text of a build-info.json, or null when it
 * is not a valid record for `version` (an older build's file describes another app).
 */
function parseBuildInfo(text, version) {
  let record;
  try {
    record = JSON.parse(text);
  } catch (error) {
    return null;
  }
  if (!record || typeof record !== 'object' || record.schema !== BUILD_INFO_SCHEMA || record.version !== version) {
    return null;
  }
  const gitCommit = normalizeCommit(record.gitCommit);
  return { gitCommit, gitDirty: gitCommit ? normalizeDirty(record.gitDirty) : null };
}

function readPackagedSource({ resourcesPath, version, packageJson, readFile }) {
  if (typeof resourcesPath === 'string' && resourcesPath) {
    try {
      const parsed = parseBuildInfo(String(readFile(path.join(resourcesPath, BUILD_INFO_FILE), 'utf8')), version);
      if (parsed) {
        return parsed;
      }
    } catch (error) {
      // Missing or unreadable: fall back to the packaged package.json.
    }
  }
  const gitCommit = normalizeCommit(packageJson && packageJson.gitCommit);
  return { gitCommit, gitDirty: gitCommit ? normalizeDirty(packageJson.gitDirty) : null };
}

/** Runs git in `cwd`; resolves its stdout, or null when git is missing or fails. */
function runGit(args, cwd) {
  return new Promise((resolve) => {
    try {
      execFile('git', args, { cwd, encoding: 'utf8', timeout: GIT_TIMEOUT_MS, windowsHide: true, maxBuffer: 4 * 1024 * 1024 },
        (error, stdout) => resolve(error ? null : String(stdout)));
    } catch (error) {
      resolve(null);
    }
  });
}

function canonicalPath(value, platform) {
  let resolved = path.resolve(value);
  try {
    resolved = fs.realpathSync.native(resolved);
  } catch (error) {
    // Compare the resolved path as it is.
  }
  return platform === 'win32' || platform === 'darwin' ? resolved.toLowerCase() : resolved;
}

/**
 * The checkout at appDir: HEAD, and whether tracked or untracked (not ignored)
 * files differ from it, as scripts/dist.js decides for builds. A folder without
 * its own .git (an extracted source ZIP, even one inside another repository) is
 * not a checkout of the app: it reports nulls, and git is not run at all, so a
 * Mac without the developer tools never sees their install prompt.
 */
async function readGitSource({ appDir, platform = process.platform, git = runGit, exists = fs.existsSync }) {
  const unknown = { gitCommit: null, gitDirty: null };
  if (typeof appDir !== 'string' || !appDir || !exists(path.join(appDir, '.git'))) {
    return unknown;
  }
  const revParse = await git(['rev-parse', '--show-toplevel', 'HEAD'], appDir);
  if (!revParse) {
    return unknown;
  }
  const [topLevel, head] = revParse.split(/\r?\n/).map((line) => line.trim());
  const gitCommit = normalizeCommit(head);
  if (!gitCommit || !topLevel || canonicalPath(topLevel, platform) !== canonicalPath(appDir, platform)) {
    return unknown;
  }
  // --no-optional-locks: a status check must not rewrite the index of a checkout in use.
  const status = await git(['--no-optional-locks', 'status', '--porcelain', '--untracked-files=normal'], appDir);
  return { gitCommit, gitDirty: status === null ? null : status.trim() !== '' };
}

/**
 * { version, gitCommit, gitDirty } of the running app.
 *   isPackaged     app.isPackaged
 *   version        app.getVersion()
 *   resourcesPath  process.resourcesPath (packaged builds)
 *   packageJson    the app's package.json (packaged fallback)
 *   appDir         app.getAppPath() (development runs)
 */
async function resolveBuildInfo({
  isPackaged,
  version,
  resourcesPath,
  packageJson = null,
  appDir,
  platform = process.platform,
  readFile = fs.readFileSync,
  git = runGit,
  exists = fs.existsSync
}) {
  let source = { gitCommit: null, gitDirty: null };
  try {
    source = isPackaged
      ? readPackagedSource({ resourcesPath, version, packageJson, readFile })
      : await readGitSource({ appDir, platform, git, exists });
  } catch (error) {
    // Unknown source; the version alone is still reported.
  }
  return { version, gitCommit: source.gitCommit, gitDirty: source.gitDirty };
}

/** Short form for the About panel: "1a2b3c4", "1a2b3c4-dirty", or null without a commit. */
function formatBuildLabel({ gitCommit, gitDirty }) {
  const commit = normalizeCommit(gitCommit);
  if (!commit) {
    return null;
  }
  return `${commit.slice(0, SHORT_COMMIT_LENGTH)}${gitDirty === true ? '-dirty' : ''}`;
}

module.exports = {
  BUILD_INFO_FILE,
  BUILD_INFO_SCHEMA,
  createBuildInfo,
  formatBuildLabel,
  normalizeCommit,
  normalizeDirty,
  parseBuildInfo,
  readGitSource,
  resolveBuildInfo,
  runGit
};
