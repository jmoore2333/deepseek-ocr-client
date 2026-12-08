#!/usr/bin/env node
/* eslint-disable no-console */
// Host distribution test: builds the real installers for this platform through
// scripts/dist.js (what `npm run dist:*` and the release workflow run) and checks:
// - fresh installers named DeepSeek-OCR-2-Client-<version>-<os>-<arch>.<ext>
//   (macOS: .dmg, Windows: .exe, Linux: .AppImage and .deb);
// - no updater metadata (latest*.yml, *.blockmap);
// - dist/SHA256SUMS.txt lists exactly those installers, with correct hashes;
// - the unpacked app passes the build smoke checks (uv, runtime files and locks,
//   build.extraResources, no bytecode, version, gitCommit/gitDirty in package.json
//   and build-info.json, macOS minimum version and seal);
// - macOS: the DMG verifies, and the app inside the mounted DMG has a valid seal
//   with a Gatekeeper verdict other than "damaged".
// Older files in dist/ are ignored: only output written by this run counts.
// dist.js refuses to build installers from a working tree with uncommitted or
// untracked files; set DEEPSEEK_OCR_ALLOW_DIRTY_BUILD=1 to test such a tree.
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawnSync } = require('child_process');
const {
  artifactPrefixFromPattern,
  isInstallerFileName,
  isUpdateMetadataFileName,
  parseSha256Sums
} = require('./lib/build-checks');
const {
  inspectPackagedApp,
  locateUnpackedApp,
  readPinnedUvVersion,
  resolveBuildCommit,
  sha256File,
  verifyMacAppSignature
} = require('./lib/package-inspection');
const { CHECKSUM_FILE, listFreshFiles } = require('./dist');

const projectRoot = path.resolve(__dirname, '..');
const pkg = require(path.join(projectRoot, 'package.json'));
const distDir = path.join(projectRoot, 'dist');
const platform = process.platform;
const arch = process.arch;
const HOST = {
  darwin: { flag: '--mac', extensions: ['.dmg'] },
  win32: { flag: '--win', extensions: ['.exe'] },
  linux: { flag: '--linux', extensions: ['.appimage', '.deb'] }
};

function log(message) {
  console.log(`[dist-host] ${message}`);
}

function run(command, args) {
  const result = spawnSync(command, args, { encoding: 'utf8', timeout: 600000 });
  return {
    status: result.error ? null : result.status,
    output: `${result.stdout || ''}${result.stderr || ''}`.trim(),
    error: result.error ? result.error.message : null
  };
}

// Verifies the app as users receive it: mounted from the DMG.
function checkMountedDmg(dmgPath, failures) {
  const verify = run('hdiutil', ['verify', dmgPath]);
  if (verify.status !== 0) {
    failures.push(`hdiutil verify failed for ${path.basename(dmgPath)}: ${verify.error || verify.output}`);
    return;
  }
  const mountPoint = fs.mkdtempSync(path.join(os.tmpdir(), 'deepseek-ocr-dmg-'));
  const attach = run('hdiutil', ['attach', '-nobrowse', '-readonly', '-noautoopen', '-mountpoint', mountPoint, dmgPath]);
  if (attach.status !== 0) {
    failures.push(`hdiutil attach failed: ${attach.error || attach.output}`);
    fs.rmSync(mountPoint, { recursive: true, force: true });
    return;
  }
  try {
    const appPath = path.join(mountPoint, `${pkg.build.productName}.app`);
    if (!fs.existsSync(appPath)) {
      failures.push(`${path.basename(dmgPath)} does not contain ${pkg.build.productName}.app`);
      return;
    }
    const signature = verifyMacAppSignature(appPath);
    failures.push(...signature.problems.map((problem) => `app inside the DMG: ${problem}`));
    log(`app inside ${path.basename(dmgPath)}: Gatekeeper verdict "${signature.spctlVerdict}"`);
  } finally {
    let detach = run('hdiutil', ['detach', mountPoint]);
    if (detach.status !== 0) {
      detach = run('hdiutil', ['detach', '-force', mountPoint]);
    }
    if (detach.status !== 0) {
      console.warn(`[dist-host] warning: could not detach ${mountPoint}: ${detach.output}`);
    } else {
      fs.rmSync(mountPoint, { recursive: true, force: true });
    }
  }
}

async function checkChecksums(installers, failures) {
  const checksumPath = path.join(distDir, CHECKSUM_FILE);
  if (!fs.existsSync(checksumPath)) {
    failures.push(`dist/${CHECKSUM_FILE} was not written`);
    return;
  }
  const entries = parseSha256Sums(fs.readFileSync(checksumPath, 'utf8'));
  const listed = entries.map((entry) => entry.name).sort();
  if (JSON.stringify(listed) !== JSON.stringify([...installers].sort())) {
    failures.push(`${CHECKSUM_FILE} lists [${listed.join(', ')}], expected [${installers.join(', ')}]`);
  }
  for (const entry of entries) {
    const filePath = path.join(distDir, entry.name);
    if (fs.existsSync(filePath) && (await sha256File(filePath)) !== entry.sha256) {
      failures.push(`${CHECKSUM_FILE} has a wrong hash for ${entry.name}`);
    }
  }
}

async function main() {
  const host = HOST[platform];
  if (!host) {
    throw new Error(`unsupported host platform ${platform}`);
  }
  const prefix = artifactPrefixFromPattern(pkg.build.artifactName, pkg.version);
  const source = resolveBuildCommit(projectRoot);
  log(`Building installers for ${platform} via scripts/dist.js ${host.flag}...`);
  const startedAt = Date.now();
  const build = spawnSync(process.execPath, [path.join(__dirname, 'dist.js'), host.flag], {
    cwd: projectRoot,
    stdio: 'inherit'
  });
  if (build.error || build.status !== 0) {
    throw new Error(`scripts/dist.js failed (${build.error ? build.error.message : `exit code ${build.status}`})`);
  }

  const failures = [];
  const fresh = listFreshFiles(distDir, startedAt);
  const installers = fresh.filter((name) => name.startsWith(prefix) && isInstallerFileName(name));
  for (const extension of host.extensions) {
    if (!installers.some((name) => name.toLowerCase().endsWith(extension))) {
      failures.push(`no fresh ${prefix}*${extension} in dist/ (fresh files: ${fresh.join(', ') || 'none'})`);
    }
  }
  installers.forEach((name) => log(`Found installer: dist/${name}`));
  const updateMetadata = fresh.filter(isUpdateMetadataFileName);
  if (updateMetadata.length) {
    failures.push(`updater metadata was generated: ${updateMetadata.join(', ')}`);
  }
  await checkChecksums(installers, failures);

  const located = locateUnpackedApp(distDir, platform, pkg.build.productName, startedAt);
  if (!located) {
    failures.push('no freshly built unpacked app found in dist/');
  } else {
    const inspection = inspectPackagedApp({
      projectRoot,
      located,
      platform,
      arch,
      pinnedVersion: readPinnedUvVersion(projectRoot, platform).version,
      expectedVersion: pkg.version,
      expectedCommit: source.commit,
      expectedDirty: source.dirty
    });
    inspection.notes.forEach(log);
    failures.push(...inspection.failures);
  }

  if (platform === 'darwin') {
    installers
      .filter((name) => name.toLowerCase().endsWith('.dmg'))
      .forEach((name) => checkMountedDmg(path.join(distDir, name), failures));
  }

  if (failures.length) {
    failures.forEach((failure) => console.error(`[dist-host] FAIL: ${failure}`));
    process.exit(1);
  }
  log('Host distribution build passed.');
}

main().catch((error) => {
  console.error(`[dist-host] FAIL: ${error.message}`);
  process.exit(1);
});
