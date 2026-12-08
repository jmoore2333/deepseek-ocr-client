#!/usr/bin/env node
/* eslint-disable no-console */
// Build smoke test: packages an unpacked app (--dir) for the host platform through
// scripts/dist.js and checks what it ships:
// - the bundled uv for this platform, executable, at the version pinned by
//   scripts/download-uv.sh (or .ps1 on Windows); no uv for another platform;
// - what the app reads at run time: the backend entry points and, when the
//   repository has requirements/runtime.json, the manifest and this platform's
//   locks (otherwise every lock in locks/ or requirements/locks/);
// - every file package.json's build.extraResources selects for this platform;
// - no Python bytecode (__pycache__, *.pyc), no updater metadata;
// - the packaged version and the embedded gitCommit (== HEAD);
// - macOS: LSMinimumSystemVersion 14.0, a valid ad-hoc seal (codesign --verify
//   --deep --strict) and a Gatekeeper verdict of "rejected", never "damaged".
const path = require('path');
const { spawnSync } = require('child_process');
const { uvBinaryName } = require('./lib/build-checks');
const {
  canExecuteOnHost,
  inspectPackagedApp,
  inspectUvBinary,
  locateUnpackedApp,
  readPinnedUvVersion,
  resolveBuildCommit
} = require('./lib/package-inspection');

const projectRoot = path.resolve(__dirname, '..');
const pkg = require(path.join(projectRoot, 'package.json'));
const distDir = path.join(projectRoot, 'dist');
const platform = process.platform;
const arch = process.arch;
const PLATFORM_FLAGS = { darwin: '--mac', win32: '--win', linux: '--linux' };

function log(message) {
  console.log(`[build-smoke] ${message}`);
}

function failAndExit(failures) {
  for (const failure of failures) {
    console.error(`[build-smoke] FAIL: ${failure}`);
  }
  process.exit(1);
}

if (!PLATFORM_FLAGS[platform]) {
  failAndExit([`unsupported host platform ${platform}`]);
}

// Fail fast, before the slow build, when the staged uv is missing or stale.
const pin = readPinnedUvVersion(projectRoot, platform);
for (const warning of pin.warnings) {
  console.warn(`[build-smoke] warning: ${warning}`);
}
const uvName = uvBinaryName(platform);
const staged = inspectUvBinary({
  filePath: path.join(projectRoot, 'runtime', uvName),
  label: `runtime/${uvName}`,
  platform,
  arch,
  pinnedVersion: pin.version,
  execute: canExecuteOnHost(platform, arch)
});
if (staged.problems.length) {
  failAndExit(staged.problems);
}
staged.notes.forEach(log);

log(`Packaging an unpacked ${platform}-${arch} build (electron-builder --dir)...`);
const startedAt = Date.now();
const build = spawnSync(process.execPath, [path.join(__dirname, 'dist.js'), PLATFORM_FLAGS[platform], '--dir'], {
  cwd: projectRoot,
  stdio: 'inherit'
});
if (build.error || build.status !== 0) {
  failAndExit([`scripts/dist.js failed (${build.error ? build.error.message : `exit code ${build.status}`})`]);
}

const located = locateUnpackedApp(distDir, platform, pkg.build.productName, startedAt);
if (!located) {
  failAndExit(['no freshly built unpacked app found in dist/']);
}
log(`Found unpacked output: dist/${located.name}`);

const { commit } = resolveBuildCommit(projectRoot);
const { failures, notes } = inspectPackagedApp({
  projectRoot,
  located,
  platform,
  arch,
  pinnedVersion: pin.version,
  expectedVersion: pkg.version,
  expectedCommit: commit
});
notes.forEach(log);
if (failures.length) {
  failAndExit(failures);
}
log('Build smoke test passed.');
