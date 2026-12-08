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
// - no Python bytecode (__pycache__, *.pyc), no updater metadata. Bytecode canaries
//   are planted next to the Python sources before packaging (and removed after),
//   so the exclusion filter is exercised even on a clean checkout;
// - the packaged version, the embedded gitCommit (== HEAD) and gitDirty, both in the
//   packaged package.json and in resources/build-info.json (written by
//   scripts/after-pack.js; the diagnostics export and the About panel read it);
// - macOS: LSMinimumSystemVersion 14.0, a valid ad-hoc seal (codesign --verify
//   --deep --strict) and a Gatekeeper verdict of "rejected", never "damaged".
const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');
const { uvBinaryName } = require('./lib/build-checks');
const {
  canExecuteOnHost,
  expandExtraResources,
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
const CANARY_NAME = 'deepseek-build-smoke-canary';

function log(message) {
  console.log(`[build-smoke] ${message}`);
}

// Plants bytecode next to the Python sources of every directory build.extraResources
// copies, the way an interpreter run would leave it. Only files this function
// creates are recorded, so removal never touches anything else.
function plantBytecodeCanaries(directories) {
  const planted = { files: [], dirs: [] };
  for (const directory of directories) {
    const hasPython = fs.readdirSync(directory.source).some((name) => name.endsWith('.py'));
    if (!hasPython) continue;
    const cacheDir = path.join(directory.source, '__pycache__');
    if (!fs.existsSync(cacheDir)) {
      fs.mkdirSync(cacheDir);
      planted.dirs.push(cacheDir);
    }
    for (const filePath of [
      path.join(cacheDir, `${CANARY_NAME}.cpython-311.pyc`),
      path.join(directory.source, `${CANARY_NAME}.pyc`),
      path.join(directory.source, `${CANARY_NAME}.pyo`)
    ]) {
      if (fs.existsSync(filePath)) continue;
      fs.writeFileSync(filePath, 'bytecode canary planted by scripts/test-build-smoke.js; must never be packaged\n', { flag: 'wx' });
      planted.files.push(filePath);
    }
  }
  return planted;
}

function removeBytecodeCanaries(planted) {
  for (const filePath of planted.files.splice(0)) {
    fs.rmSync(filePath, { force: true });
  }
  for (const dir of planted.dirs.splice(0)) {
    try {
      fs.rmdirSync(dir); // only if still empty: never removes bytecode it did not create
    } catch (error) {
      // Not empty (an interpreter wrote real bytecode meanwhile) or already gone.
    }
  }
}

const planted = { files: [], dirs: [] };
process.on('exit', () => removeBytecodeCanaries(planted));
for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => {
    removeBytecodeCanaries(planted);
    process.exit(1);
  });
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

const declared = expandExtraResources({ projectRoot, buildConfig: pkg.build, platform, arch });
const canaries = plantBytecodeCanaries(declared.sourceDirectories);
planted.files.push(...canaries.files);
planted.dirs.push(...canaries.dirs);
if (!planted.files.length) {
  failAndExit(['no packaged Python source folder found to plant bytecode canaries in (expected backend/)']);
}
log(`Planted ${planted.files.length} bytecode canaries: ${planted.files.map((file) => path.relative(projectRoot, file)).join(', ')}`);

// The same source state dist.js records (canaries are gitignored, so they do not count).
const source = resolveBuildCommit(projectRoot);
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

const { failures, notes } = inspectPackagedApp({
  projectRoot,
  located,
  platform,
  arch,
  pinnedVersion: pin.version,
  expectedVersion: pkg.version,
  expectedCommit: source.commit,
  expectedDirty: source.dirty
});
notes.forEach(log);
removeBytecodeCanaries(planted);
if (failures.length) {
  failAndExit(failures);
}
log('No planted bytecode canary was packaged.');
log('Build smoke test passed.');
