'use strict';
// File-system and process helpers shared by the packaging hooks (before-pack.js,
// after-pack.js), dist.js and the build smoke tests. Build-time only.
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');
const {
  classifySpctlOutput,
  describeExecutableMismatch,
  detectExecutableFormat,
  findAsarEntry,
  formatSha256Sums,
  isGitSha,
  isPythonBytecodePath,
  isUpdateMetadataFileName,
  parseAsarHeader,
  parsePinnedUvVersionFromPowerShell,
  parsePinnedUvVersionFromShell,
  parseUvVersionOutput,
  readPlistString,
  uvBinaryName
} = require('./build-checks');

const MINIMUM_MACOS_VERSION = '14.0';
const LOCK_DIRECTORIES = ['locks', 'requirements'];
const REQUIRED_BACKEND_FILES = ['backend/__init__.py', 'backend/ocr_server.py', 'backend/mcp_server.py', 'requirements.txt'];

function readTextIfExists(filePath) {
  try {
    return fs.readFileSync(filePath, 'utf8');
  } catch (error) {
    if (error.code === 'ENOENT') return null;
    throw error;
  }
}

// The uv version the download scripts pin. Windows builds use download-uv.ps1,
// everything else download-uv.sh. Never hard-coded here: WS-5 owns the pin.
function readPinnedUvVersion(projectRoot, platform) {
  const shellText = readTextIfExists(path.join(projectRoot, 'scripts', 'download-uv.sh'));
  const psText = readTextIfExists(path.join(projectRoot, 'scripts', 'download-uv.ps1'));
  const shellPin = shellText ? parsePinnedUvVersionFromShell(shellText) : null;
  const psPin = psText ? parsePinnedUvVersionFromPowerShell(psText) : null;
  const warnings = [];
  if (shellPin && psPin && shellPin !== psPin) {
    warnings.push(`scripts/download-uv.sh pins uv ${shellPin} but scripts/download-uv.ps1 pins ${psPin}`);
  }
  if (platform === 'win32' && psPin) {
    return { version: psPin, source: 'scripts/download-uv.ps1', warnings };
  }
  if (shellPin) {
    return { version: shellPin, source: 'scripts/download-uv.sh', warnings };
  }
  warnings.push('scripts/download-uv.sh pins no uv version; skipping the uv version check');
  return { version: null, source: null, warnings };
}

function downloadInstructions(platform) {
  return platform === 'win32'
    ? 'Run `powershell -ExecutionPolicy Bypass -File scripts/download-uv.ps1` (delete runtime/uv.exe first if it is stale).'
    : 'Run `bash scripts/download-uv.sh` (delete runtime/uv first if it is stale).';
}

function normalizeHostPlatform(platform) {
  return platform === 'mas' ? 'darwin' : platform;
}

function canExecuteOnHost(platform, arch, host = { platform: process.platform, arch: process.arch }) {
  if (normalizeHostPlatform(platform) !== host.platform) return false;
  return arch === host.arch || (host.platform === 'darwin' && arch === 'universal');
}

function readFileHead(filePath, length = 4096) {
  const fd = fs.openSync(filePath, 'r');
  try {
    const buffer = Buffer.alloc(length);
    const read = fs.readSync(fd, buffer, 0, length, 0);
    return buffer.subarray(0, read);
  } finally {
    fs.closeSync(fd);
  }
}

function runUvVersion(filePath, exec = spawnSync) {
  const result = exec(filePath, ['--version'], { encoding: 'utf8', timeout: 30000, windowsHide: true });
  if (result.error) {
    return { version: null, output: '', error: result.error.message };
  }
  const output = `${result.stdout || ''}${result.stderr || ''}`.trim();
  if (result.status !== 0) {
    return { version: null, output, error: `exited with ${result.status}` };
  }
  return { version: parseUvVersionOutput(output), output, error: null };
}

// Checks one uv binary (the staged runtime/uv before packaging, or the packaged
// copy). `label` names it in messages. Returns { problems, notes }.
function inspectUvBinary({ filePath, label, platform, arch, pinnedVersion, execute, exec = spawnSync }) {
  const problems = [];
  const notes = [];
  let stat;
  try {
    stat = fs.statSync(filePath);
  } catch (error) {
    problems.push(`${label} is missing. ${downloadInstructions(platform)}`);
    return { problems, notes };
  }
  if (!stat.isFile()) {
    problems.push(`${label} is not a file`);
    return { problems, notes };
  }
  if (platform !== 'win32' && process.platform !== 'win32' && (stat.mode & 0o111) === 0) {
    problems.push(`${label} is not executable`);
  }
  const detected = detectExecutableFormat(readFileHead(filePath));
  for (const mismatch of describeExecutableMismatch(detected, platform, arch)) {
    problems.push(`${label} ${mismatch}. ${downloadInstructions(platform)}`);
  }
  if (!execute) {
    notes.push(`${label}: ${detected.format}/${detected.arch} (not executed: target differs from this host)`);
    return { problems, notes };
  }
  const run = runUvVersion(filePath, exec);
  if (!run.version) {
    problems.push(`${label} --version failed: ${run.error || run.output || 'no version in output'}`);
  } else if (pinnedVersion && run.version !== pinnedVersion) {
    problems.push(`${label} is uv ${run.version}, but the pinned version is ${pinnedVersion}. ${downloadInstructions(platform)}`);
  } else {
    notes.push(`${label}: uv ${run.version}${pinnedVersion ? ' (matches the pin)' : ' (no pin to compare)'}`);
  }
  return { problems, notes };
}

function walkFiles(rootDir, onEntry, relative = '') {
  const absolute = path.join(rootDir, relative);
  for (const entry of fs.readdirSync(absolute, { withFileTypes: true })) {
    const childRelative = relative ? `${relative}/${entry.name}` : entry.name;
    onEntry(childRelative, entry);
    if (entry.isDirectory()) {
      walkFiles(rootDir, onEntry, childRelative);
    }
  }
}

// Relative paths of __pycache__ folders and .pyc/.pyo files under rootDir.
function findPythonBytecode(rootDir) {
  const found = [];
  walkFiles(rootDir, (relativePath, entry) => {
    if (isPythonBytecodePath(relativePath) && !isPythonBytecodePath(path.posix.dirname(relativePath))) {
      found.push(entry.isDirectory() ? `${relativePath}/` : relativePath);
    }
  });
  return found.sort();
}

// Lock files the app must ship: every *.txt in locks/ or requirements/ when those
// folders exist in the repository (WS-5 decides which exist).
function findLockFiles(projectRoot) {
  const files = [];
  for (const directory of LOCK_DIRECTORIES) {
    const absolute = path.join(projectRoot, directory);
    if (!fs.existsSync(absolute) || !fs.statSync(absolute).isDirectory()) continue;
    walkFiles(absolute, (relativePath, entry) => {
      if (entry.isFile() && relativePath.toLowerCase().endsWith('.txt')) {
        files.push(`${directory}/${relativePath}`);
      }
    });
  }
  return files.sort();
}

// Reads one file from an asar archive without extracting it. Returns null if absent.
function readAsarFile(asarPath, innerPath) {
  const fd = fs.openSync(asarPath, 'r');
  try {
    const sizes = Buffer.alloc(16);
    fs.readSync(fd, sizes, 0, 16, 0);
    const prefix = Buffer.alloc(16 + sizes.readUInt32LE(12));
    fs.readSync(fd, prefix, 0, prefix.length, 0);
    const { header, dataOffset } = parseAsarHeader(prefix);
    const entry = findAsarEntry(header, innerPath);
    if (!entry) return null;
    if (entry.unpacked) {
      return fs.readFileSync(path.join(`${asarPath}.unpacked`, ...innerPath.split('/')));
    }
    const data = Buffer.alloc(entry.size);
    fs.readSync(fd, data, 0, entry.size, dataOffset + Number(entry.offset));
    return data;
  } finally {
    fs.closeSync(fd);
  }
}

function newestMtimeMs(filePath) {
  try {
    return fs.statSync(filePath).mtimeMs;
  } catch (error) {
    return -Infinity;
  }
}

// Finds the unpacked app electron-builder produced in distDir for `platform`
// after `sinceMs` (a build start time; stale folders from older builds are ignored).
function locateUnpackedApp(distDir, platform, productFilename, sinceMs) {
  if (!fs.existsSync(distDir)) return null;
  const candidates = [];
  for (const entry of fs.readdirSync(distDir, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    let resourcesDir;
    let appBundle = null;
    if ((platform === 'darwin' || platform === 'mas') && /^(mac|mas)(-[a-z0-9]+)?$/.test(entry.name)) {
      appBundle = path.join(distDir, entry.name, `${productFilename}.app`);
      resourcesDir = path.join(appBundle, 'Contents', 'Resources');
    } else if (platform === 'win32' && /^win(-[a-z0-9]+)?-unpacked$/.test(entry.name)) {
      resourcesDir = path.join(distDir, entry.name, 'resources');
    } else if (platform === 'linux' && /^linux(-[a-z0-9]+)?-unpacked$/.test(entry.name)) {
      resourcesDir = path.join(distDir, entry.name, 'resources');
    } else {
      continue;
    }
    // app.asar is rewritten by every build, so its mtime tells fresh output from stale.
    const builtAt = newestMtimeMs(path.join(resourcesDir, 'app.asar'));
    if (builtAt >= sinceMs - 2000) {
      candidates.push({ name: entry.name, dir: path.join(distDir, entry.name), appBundle, resourcesDir, builtAt });
    }
  }
  candidates.sort((a, b) => b.builtAt - a.builtAt);
  return candidates[0] || null;
}

function runQuiet(exec, command, args) {
  const result = exec(command, args, { encoding: 'utf8', timeout: 300000 });
  return {
    status: result.error ? null : result.status,
    output: `${result.stdout || ''}${result.stderr || ''}`.trim(),
    error: result.error ? result.error.message : null
  };
}

// Ad-hoc re-seal of a macOS app bundle. Must run after every file is in place.
function adHocSignMacApp(appPath, exec = spawnSync) {
  const result = runQuiet(exec, 'codesign', ['--force', '--deep', '--sign', '-', appPath]);
  if (result.status !== 0) {
    throw new Error(`codesign --force --deep --sign - failed for ${appPath}: ${result.error || result.output}`);
  }
}

function verifyCodesign(appPath, exec = spawnSync) {
  const codesign = runQuiet(exec, 'codesign', ['--verify', '--deep', '--strict', '--verbose=2', appPath]);
  // --verbose=2 lists every nested bundle as --prepared/--validated; keep only the findings.
  const findings = codesign.output
    .split('\n')
    .filter((line) => !/^--(prepared|validated):/.test(line))
    .join('\n');
  const problems = codesign.status === 0 ? [] : [`codesign --verify --deep --strict failed: ${codesign.error || findings}`];
  return { problems, output: codesign.output };
}

// codesign must verify the whole bundle strictly, and Gatekeeper must give its
// ordinary verdict ('rejected' for ad-hoc builds), never "damaged".
function verifyMacAppSignature(appPath, exec = spawnSync) {
  const codesign = verifyCodesign(appPath, exec);
  const problems = [...codesign.problems];
  const spctl = runQuiet(exec, 'spctl', ['--assess', '--type', 'execute', '-vv', appPath]);
  const spctlVerdict = spctl.error ? 'unknown' : classifySpctlOutput(spctl.output);
  if (spctlVerdict === 'damaged' || spctlVerdict === 'unknown') {
    problems.push(`spctl verdict is ${spctlVerdict}: ${spctl.error || spctl.output}`);
  }
  return { problems, codesignOutput: codesign.output, spctlVerdict, spctlOutput: spctl.output };
}

function gitOutput(projectRoot, args, exec = spawnSync) {
  const result = exec('git', args, { cwd: projectRoot, encoding: 'utf8', timeout: 30000, windowsHide: true });
  if (result.error || result.status !== 0) return null;
  return String(result.stdout || '').trim();
}

// The commit being built: the checked-out HEAD, or GITHUB_SHA when git is unavailable.
function resolveBuildCommit(projectRoot, env = process.env, exec = spawnSync) {
  const head = gitOutput(projectRoot, ['rev-parse', 'HEAD'], exec);
  if (isGitSha(head)) {
    const status = gitOutput(projectRoot, ['status', '--porcelain', '--untracked-files=no'], exec);
    return { commit: head, dirty: status === null ? null : status.length > 0 };
  }
  if (isGitSha(env.GITHUB_SHA)) {
    return { commit: env.GITHUB_SHA, dirty: null };
  }
  return { commit: null, dirty: null };
}

// Everything the packaged resources must (not) contain. Returns { failures, notes }.
function inspectPackagedApp({ projectRoot, located, platform, arch, pinnedVersion, expectedVersion, expectedCommit, exec = spawnSync }) {
  const failures = [];
  const notes = [];
  const { resourcesDir } = located;
  const resourcePath = (relative) => path.join(resourcesDir, ...relative.split('/'));

  const asarPath = resourcePath('app.asar');
  let packagedManifest = null;
  try {
    const manifestBuffer = readAsarFile(asarPath, 'package.json');
    if (!manifestBuffer) {
      failures.push('app.asar has no package.json');
    } else {
      packagedManifest = JSON.parse(manifestBuffer.toString('utf8'));
    }
  } catch (error) {
    failures.push(`cannot read package.json from app.asar: ${error.message}`);
  }
  if (packagedManifest) {
    if (packagedManifest.version !== expectedVersion) {
      failures.push(`packaged version is ${packagedManifest.version}, expected ${expectedVersion}`);
    }
    if (expectedCommit) {
      if (String(packagedManifest.gitCommit) !== expectedCommit) {
        failures.push(`packaged gitCommit is ${packagedManifest.gitCommit}, expected HEAD ${expectedCommit}`);
      } else {
        notes.push(`embedded gitCommit ${expectedCommit}`);
      }
    } else {
      notes.push('git is unavailable; embedded gitCommit not compared');
    }
  }

  for (const relative of REQUIRED_BACKEND_FILES) {
    if (!fs.existsSync(resourcePath(relative))) {
      failures.push(`resources/${relative} is missing`);
    }
  }

  for (const relative of findLockFiles(projectRoot)) {
    if (!fs.existsSync(resourcePath(relative))) {
      failures.push(`lock file resources/${relative} is missing`);
    }
  }

  const uvName = uvBinaryName(platform);
  const uvCheck = inspectUvBinary({
    filePath: resourcePath(`runtime/${uvName}`),
    label: `resources/runtime/${uvName}`,
    platform,
    arch,
    pinnedVersion,
    execute: canExecuteOnHost(platform, arch),
    exec
  });
  failures.push(...uvCheck.problems);
  notes.push(...uvCheck.notes);
  const foreignUv = resourcePath(`runtime/${uvName === 'uv' ? 'uv.exe' : 'uv'}`);
  if (fs.existsSync(foreignUv)) {
    failures.push(`resources/runtime/${path.basename(foreignUv)} belongs to another platform and must not ship`);
  }

  const bytecode = findPythonBytecode(resourcesDir);
  if (bytecode.length) {
    failures.push(`Python bytecode must not ship (it embeds the builder's paths): ${bytecode.join(', ')}`);
  }

  const updateMetadata = fs.readdirSync(resourcesDir).filter(isUpdateMetadataFileName);
  if (updateMetadata.length) {
    failures.push(`update metadata must not ship (the app has no updater): ${updateMetadata.join(', ')}`);
  }

  if ((platform === 'darwin' || platform === 'mas') && located.appBundle) {
    const plist = readTextIfExists(path.join(located.appBundle, 'Contents', 'Info.plist'));
    const minimum = plist ? readPlistString(plist, 'LSMinimumSystemVersion') : null;
    if (minimum !== MINIMUM_MACOS_VERSION) {
      failures.push(`Info.plist LSMinimumSystemVersion is ${minimum}, expected ${MINIMUM_MACOS_VERSION}`);
    }
    if (process.platform === 'darwin') {
      const signature = verifyMacAppSignature(located.appBundle, exec);
      failures.push(...signature.problems);
      notes.push(`Gatekeeper verdict: ${signature.spctlVerdict} (ad-hoc builds are expected to be rejected, never damaged)`);
    }
  }
  return { failures, notes };
}

function sha256File(filePath) {
  return new Promise((resolve, reject) => {
    const hash = crypto.createHash('sha256');
    fs.createReadStream(filePath)
      .on('error', reject)
      .on('data', (chunk) => hash.update(chunk))
      .on('end', () => resolve(hash.digest('hex')));
  });
}

async function writeChecksumsFile(directory, fileNames, outputName = 'SHA256SUMS.txt') {
  const entries = [];
  for (const name of fileNames) {
    entries.push({ name, sha256: await sha256File(path.join(directory, name)) });
  }
  const outputPath = path.join(directory, outputName);
  fs.writeFileSync(outputPath, formatSha256Sums(entries));
  return outputPath;
}

module.exports = {
  LOCK_DIRECTORIES,
  MINIMUM_MACOS_VERSION,
  REQUIRED_BACKEND_FILES,
  adHocSignMacApp,
  canExecuteOnHost,
  findLockFiles,
  findPythonBytecode,
  inspectPackagedApp,
  inspectUvBinary,
  locateUnpackedApp,
  readAsarFile,
  readPinnedUvVersion,
  resolveBuildCommit,
  sha256File,
  verifyCodesign,
  verifyMacAppSignature,
  writeChecksumsFile
};
