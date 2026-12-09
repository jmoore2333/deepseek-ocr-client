#!/usr/bin/env node
/* eslint-disable no-console */
// Builds the app with electron-builder: `npm run dist:mac|dist:win|dist:linux`, the
// build smoke tests and the release workflow all come through here.
//
//   node scripts/dist.js --mac|--win|--linux [--dir] [targets] [electron-builder options]
//
// On top of a plain electron-builder run it:
// - embeds the commit being built as "gitCommit" in the packaged package.json, and
//   "gitDirty" (true when the working tree had uncommitted or untracked files), so
//   every artifact records its source (the release workflow builds from the tag).
//   The afterPack hook (scripts/after-pack.js) writes the same values into
//   resources/build-info.json, which the app's diagnostics export reports;
// - refuses to build installers from a dirty working tree, because they would claim
//   a commit they do not match; set DEEPSEEK_OCR_ALLOW_DIRTY_BUILD=1 to build
//   anyway (for testing; gitDirty is then true). --dir builds are always allowed;
// - never publishes (--publish never), and keeps CSC_IDENTITY_AUTO_DISCOVERY=false
//   unless the caller sets it, so no stray keychain identity signs a release;
// - deletes only what this build regenerates (this version's installers for this
//   platform, and SHA256SUMS.txt); anything else in dist/, such as older releases
//   or another platform's installers, is kept. --dir builds delete nothing;
// - after the build, rejects updater metadata, checks the macOS app's seal and
//   writes dist/SHA256SUMS.txt (bare file names) for the installers it produced.
// runtime/uv(.exe) is verified by the beforePack hook (scripts/before-pack.js).
const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');
const { artifactPrefixFromPattern, isInstallerFileName, isUpdateMetadataFileName } = require('./lib/build-checks');
const {
  locateUnpackedApp,
  resolveBuildCommit,
  verifyMacAppSignature,
  writeChecksumsFile
} = require('./lib/package-inspection');

const projectRoot = path.resolve(__dirname, '..');
const CHECKSUM_FILE = 'SHA256SUMS.txt';
const ALLOW_DIRTY_ENV = 'DEEPSEEK_OCR_ALLOW_DIRTY_BUILD';
// electron-builder's ${os} macro for each platform.
const OS_TOKENS = { darwin: 'mac', win32: 'win', linux: 'linux' };
const PLATFORM_FLAGS = {
  '--mac': 'darwin',
  '--macos': 'darwin',
  '-m': 'darwin',
  '--win': 'win32',
  '--windows': 'win32',
  '-w': 'win32',
  '--linux': 'linux',
  '-l': 'linux'
};

function parseDistArgs(argv) {
  const platforms = argv.filter((arg) => Object.prototype.hasOwnProperty.call(PLATFORM_FLAGS, arg));
  if (platforms.length !== 1) {
    throw new Error('Pass exactly one of --mac, --win or --linux.');
  }
  if (argv.some((arg) => arg === '--publish' || arg === '-p' || arg.startsWith('--publish='))) {
    throw new Error('dist.js never publishes; drop the --publish option.');
  }
  return { platform: PLATFORM_FLAGS[platforms[0]], isDir: argv.includes('--dir'), builderArgs: [...argv] };
}

function readPackageJson() {
  return JSON.parse(fs.readFileSync(path.join(projectRoot, 'package.json'), 'utf8'));
}

function getDistDir(buildConfig) {
  const output = buildConfig.directories && buildConfig.directories.output;
  return path.resolve(projectRoot, output || 'dist');
}

// Files a build of this version for this platform will write again. Older
// releases and other platforms' installers stay untouched.
function removeRegeneratedOutputs(distDir, artifactPrefix, log = console.log) {
  if (!fs.existsSync(distDir)) return [];
  const removed = [];
  for (const entry of fs.readdirSync(distDir, { withFileTypes: true })) {
    if (!entry.isFile()) continue;
    if (entry.name === CHECKSUM_FILE || entry.name.startsWith(artifactPrefix)) {
      fs.rmSync(path.join(distDir, entry.name), { force: true });
      removed.push(entry.name);
      log(`[dist] removed previous output dist/${entry.name}`);
    }
  }
  return removed;
}

function listFreshFiles(distDir, sinceMs) {
  if (!fs.existsSync(distDir)) return [];
  return fs
    .readdirSync(distDir, { withFileTypes: true })
    .filter((entry) => entry.isFile() && fs.statSync(path.join(distDir, entry.name)).mtimeMs >= sinceMs - 2000)
    .map((entry) => entry.name)
    .sort();
}

// Installers (not --dir builds) from a working tree that differs from HEAD would
// record a commit whose contents they do not match. Returns an error message, or
// null when the build may go ahead.
function checkSourceState({ isDir, commit, dirty, changes }, env = process.env) {
  if (isDir || !commit || dirty !== true || env[ALLOW_DIRTY_ENV] === '1') {
    return null;
  }
  const listed = changes.slice(0, 10).map((line) => `    ${line}`).join('\n');
  const more = changes.length > 10 ? `\n    ... and ${changes.length - 10} more` : '';
  return (
    `the working tree has uncommitted or untracked files, so the installers would claim commit ${commit} without matching it:\n` +
    `${listed}${more}\n` +
    `Commit or remove these changes and build again. To build anyway for testing, set ${ALLOW_DIRTY_ENV}=1 ` +
    '(the packaged package.json then records "gitDirty": true); do not publish such a build.'
  );
}

// Extra electron-builder arguments that record the source in the packaged package.json.
// electron-builder turns the strings "true"/"false" into booleans.
function sourceMetadataArgs(commit, dirty) {
  if (!commit) return [];
  const args = [`-c.extraMetadata.gitCommit=${commit}`];
  if (typeof dirty === 'boolean') {
    args.push(`-c.extraMetadata.gitDirty=${dirty}`);
  }
  return args;
}

function runElectronBuilder(builderArgs, sourceArgs) {
  const cliPath = path.join(projectRoot, 'node_modules', 'electron-builder', 'cli.js');
  const args = [cliPath, ...builderArgs, '--publish', 'never', ...sourceArgs];
  const env = { ...process.env };
  if (env.CSC_IDENTITY_AUTO_DISCOVERY === undefined) {
    env.CSC_IDENTITY_AUTO_DISCOVERY = 'false';
  }
  console.log(`[dist] electron-builder ${args.slice(1).join(' ')}`);
  const result = spawnSync(process.execPath, args, { cwd: projectRoot, stdio: 'inherit', env });
  if (result.error) {
    throw new Error(`could not run electron-builder: ${result.error.message}`);
  }
  return result.status === null ? 1 : result.status;
}

async function main(argv) {
  const { platform, isDir, builderArgs } = parseDistArgs(argv);
  const pkg = readPackageJson();
  const buildConfig = pkg.build || {};
  const distDir = getDistDir(buildConfig);
  const artifactPrefix = `${artifactPrefixFromPattern(buildConfig.artifactName, pkg.version)}${OS_TOKENS[platform]}-`;

  const source = resolveBuildCommit(projectRoot);
  const { commit, dirty } = source;
  if (commit) {
    console.log(`[dist] building ${pkg.version} from ${commit}${dirty ? ' (working tree has uncommitted or untracked files: gitDirty=true)' : ''}`);
  } else {
    console.warn('[dist] warning: no git commit found; the build will not record its source commit');
  }
  const refusal = checkSourceState({ isDir, ...source });
  if (refusal) {
    console.error(`[dist] refusing to build installers: ${refusal}`);
    return 1;
  }

  if (!isDir) {
    removeRegeneratedOutputs(distDir, artifactPrefix);
  }
  const startedAt = Date.now();
  const status = runElectronBuilder(builderArgs, sourceMetadataArgs(commit, dirty));
  if (status !== 0) {
    console.error(`[dist] electron-builder failed with exit code ${status}`);
    return status;
  }

  const failures = [];
  const fresh = listFreshFiles(distDir, startedAt);
  const updateMetadata = fresh.filter(isUpdateMetadataFileName);
  if (updateMetadata.length) {
    failures.push(`updater metadata was generated (the app has no updater): ${updateMetadata.join(', ')}`);
  }

  if (platform === 'darwin' && process.platform === 'darwin') {
    const located = locateUnpackedApp(distDir, platform, buildConfig.productName, startedAt);
    if (!located) {
      failures.push('no freshly built .app found in dist/');
    } else {
      const signature = verifyMacAppSignature(located.appBundle);
      failures.push(...signature.problems);
      if (!signature.problems.length) {
        console.log(`[dist] ${located.name}: codesign verified; Gatekeeper verdict "${signature.spctlVerdict}"`);
      }
    }
  }

  if (!isDir) {
    const installers = fresh.filter((name) => name.startsWith(artifactPrefix) && isInstallerFileName(name));
    if (!installers.length) {
      failures.push(`no installer named ${artifactPrefix}* was produced`);
    } else {
      const checksumPath = await writeChecksumsFile(distDir, installers, CHECKSUM_FILE);
      console.log(`[dist] wrote ${path.relative(projectRoot, checksumPath)} for: ${installers.join(', ')}`);
    }
  }

  if (failures.length) {
    for (const failure of failures) {
      console.error(`[dist] FAIL: ${failure}`);
    }
    return 1;
  }
  console.log('[dist] done');
  return 0;
}

if (require.main === module) {
  main(process.argv.slice(2)).then(
    (code) => process.exit(code),
    (error) => {
      console.error(`[dist] ${error.message}`);
      process.exit(1);
    }
  );
}

module.exports = {
  ALLOW_DIRTY_ENV,
  CHECKSUM_FILE,
  OS_TOKENS,
  checkSourceState,
  listFreshFiles,
  parseDistArgs,
  removeRegeneratedOutputs,
  sourceMetadataArgs
};
