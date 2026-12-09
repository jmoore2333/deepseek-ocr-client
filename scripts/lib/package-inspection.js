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
const { checkPackagedBuildInfo } = require('./build-info-file');

const MINIMUM_MACOS_VERSION = '14.0';
// Files the packaged app reads at run time, whatever build.extraResources says.
const REQUIRED_BACKEND_FILES = ['backend/__init__.py', 'backend/ocr_server.py', 'backend/mcp_server.py'];
// The managed-runtime manifest (pinned Python/uv, one hash lock per runtime target).
// First-run setup reads it and the lock of the detected target from resources/.
const RUNTIME_MANIFEST = 'requirements/runtime.json';
// Without a manifest, every *.txt in these folders is treated as a lock that must ship.
const LOCK_DIRECTORIES = ['locks', 'requirements/locks'];
// build.<key>.extraResources applies to these electron-builder platforms.
const PLATFORM_CONFIG_KEYS = { darwin: 'mac', mas: 'mas', win32: 'win', linux: 'linux' };
// electron-builder's ${os} macro.
const OS_MACROS = { darwin: 'mac', mas: 'mac', win32: 'win', linux: 'linux' };

function readTextIfExists(filePath) {
  try {
    return fs.readFileSync(filePath, 'utf8');
  } catch (error) {
    if (error.code === 'ENOENT') return null;
    throw error;
  }
}

// The uv version the download scripts pin. Windows builds use download-uv.ps1,
// everything else download-uv.sh. Never hard-coded here: those scripts own the pin.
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

function isDirectory(filePath) {
  try {
    return fs.statSync(filePath).isDirectory();
  } catch (error) {
    return false;
  }
}

// Every *.txt lock under locks/ or requirements/locks/ (used only when the
// repository has no runtime manifest naming its locks).
function findLockFiles(projectRoot) {
  const files = [];
  for (const directory of LOCK_DIRECTORIES) {
    const absolute = path.join(projectRoot, ...directory.split('/'));
    if (!isDirectory(absolute)) continue;
    walkFiles(absolute, (relativePath, entry) => {
      if (entry.isFile() && relativePath.toLowerCase().endsWith('.txt')) {
        files.push(`${directory}/${relativePath}`);
      }
    });
  }
  return files.sort();
}

// What the packaged app needs at run time, independent of how package.json
// copies it: the backend entry points and, when the repository has a runtime
// manifest (requirements/runtime.json), the manifest plus the lock of every
// runtime target for this platform/architecture (first-run setup installs from
// it). Without a manifest, every lock in locks/ or requirements/locks/.
// Returns { files, problems, notes, manifestUvVersion }.
function listRequiredRuntimeFiles(projectRoot, platform, arch) {
  const files = [...REQUIRED_BACKEND_FILES];
  const problems = [];
  const notes = [];
  let manifestUvVersion = null;
  const manifestText = readTextIfExists(path.join(projectRoot, ...RUNTIME_MANIFEST.split('/')));
  if (manifestText === null) {
    const locks = findLockFiles(projectRoot);
    files.push(...locks);
    if (locks.length) notes.push(`no ${RUNTIME_MANIFEST}; requiring every lock in ${LOCK_DIRECTORIES.join('/ and ')}/`);
    return { files, problems, notes, manifestUvVersion };
  }
  files.push(RUNTIME_MANIFEST);
  let manifest;
  try {
    manifest = JSON.parse(manifestText);
  } catch (error) {
    problems.push(`${RUNTIME_MANIFEST} is not valid JSON: ${error.message}`);
    return { files, problems, notes, manifestUvVersion };
  }
  if (typeof manifest.uv_version === 'string') {
    manifestUvVersion = manifest.uv_version;
  }
  if (!Array.isArray(manifest.targets)) {
    problems.push(`${RUNTIME_MANIFEST} has no "targets" list; cannot tell which lock files must ship`);
    return { files, problems, notes, manifestUvVersion };
  }
  const targetPlatform = normalizeHostPlatform(platform);
  const targets = manifest.targets.filter((target) => target && target.platform === targetPlatform && target.arch === arch);
  if (!targets.length) {
    problems.push(`${RUNTIME_MANIFEST} has no runtime target for ${targetPlatform}-${arch}: first-run setup of this build would have nothing to install`);
  }
  for (const target of targets) {
    const lock = typeof target.lock === 'string' ? target.lock.replace(/\\/g, '/') : '';
    if (!lock || lock.startsWith('/') || lock.split('/').includes('..')) {
      problems.push(`${RUNTIME_MANIFEST} target ${target.id} has an invalid lock path: ${target.lock}`);
      continue;
    }
    const relative = `requirements/${lock}`;
    if (!files.includes(relative)) files.push(relative);
  }
  return { files, problems, notes, manifestUvVersion };
}

// The minimatch electron-builder itself copies files with (app-builder-lib's
// dependency: v5 for electron-builder 24, v10 for 26), so the expectations below use
// the same glob semantics as the copy step. Resolved from this repository's
// node_modules, the ones scripts/dist.js runs electron-builder from.
function loadMinimatchClass(fromDir = __dirname) {
  const bases = [];
  try {
    bases.push(path.dirname(require.resolve('app-builder-lib/package.json', { paths: [fromDir] })));
  } catch (error) {
    // Fall back to whatever minimatch resolves from here.
  }
  bases.push(fromDir);
  for (const base of bases) {
    try {
      const loaded = require(require.resolve('minimatch', { paths: [base] }));
      const Minimatch = loaded.Minimatch || (loaded.minimatch && loaded.minimatch.Minimatch);
      if (typeof Minimatch === 'function') return Minimatch;
    } catch (error) {
      // Try the next location.
    }
  }
  throw new Error('minimatch (an electron-builder dependency) is not installed; run `npm ci`');
}

// electron-builder's macros in extraResources paths and filters. Returns null when
// a macro this check cannot expand remains.
function expandBuildMacros(value, { platform, arch, env = process.env }) {
  let unknown = false;
  const expanded = String(value).replace(/\$\{([^}]*)\}/g, (whole, name) => {
    if (name === 'arch') return arch;
    if (name === 'os') return OS_MACROS[platform] || platform;
    if (name === 'platform') return platform;
    if (name.startsWith('env.') && env[name.slice(4)] !== undefined) return env[name.slice(4)];
    unknown = true;
    return whole;
  });
  return unknown ? null : expanded;
}

function hasGlobMagic(parsed) {
  return parsed.set.length > 1 || parsed.set[0].some((part) => typeof part !== 'string');
}

// The filter electron-builder applies when it copies a directory listed in
// extraResources (FileMatcher.createFilter + minimatchAll in app-builder-lib 24/26):
// - no patterns, or only negated ones, means "**/*" first;
// - a pattern without a dot and without glob magic also matches everything below it;
// - patterns apply in order: while unmatched only inclusions are tried, once matched
//   only exclusions; directories match partially, so they are entered when
//   something below them could match;
// - a directory the filter rejects is not entered at all.
// Returns (relativePosixPath, isDirectory) => boolean.
function createExtraResourceFilter(Minimatch, patterns) {
  let normalized = (patterns == null ? [] : Array.isArray(patterns) ? patterns : [patterns]).map((pattern) => {
    const text = String(pattern).replace(/\\/g, '/');
    return path.posix.normalize(text.startsWith('./') ? text.slice(2) : text);
  });
  if (normalized.length === 0 || normalized.every((pattern) => pattern.startsWith('!'))) {
    normalized = ['**/*', ...normalized];
  }
  const parsed = [];
  for (const pattern of normalized) {
    const matcher = new Minimatch(pattern, { dot: true });
    parsed.push(matcher);
    if (!pattern.includes('.') && !hasGlobMagic(matcher)) {
      parsed.push(new Minimatch(`${pattern}/**/*`, { dot: true }));
    }
  }
  return (relativePath, directory) => {
    if (relativePath === 'node_modules') return false; // electron-builder 26 never copies a root node_modules
    const subject = relativePath.endsWith('/node_modules') ? `${relativePath}/` : relativePath;
    let match = false;
    for (const matcher of parsed) {
      if (match !== matcher.negate) continue;
      match = matcher.match(subject, directory && !matcher.negate);
    }
    return match;
  };
}

// build.extraResources plus build.<mac|win|linux>.extraResources for `platform`.
function listExtraResourceEntries(buildConfig, platform) {
  const config = buildConfig || {};
  const key = PLATFORM_CONFIG_KEYS[platform];
  const asList = (value) => (value == null ? [] : Array.isArray(value) ? value : [value]);
  return [...asList(config.extraResources), ...asList(key && config[key] ? config[key].extraResources : null)];
}

// Every file build.extraResources selects for `platform`, with the path it must
// have under resources/. electron-builder only warns about a missing source and
// packages the app without it, so missing sources are problems here.
// Returns { files: [{ source, sourceRelative, destination }], sourceDirectories, problems, notes }.
function expandExtraResources({ projectRoot, buildConfig, platform, arch, env = process.env, Minimatch }) {
  const files = [];
  const sourceDirectories = [];
  const problems = [];
  const notes = [];
  const macroContext = { platform, arch, env };
  let MinimatchClass = Minimatch;
  for (const entry of listExtraResourceEntries(buildConfig, platform)) {
    if (typeof entry === 'string') {
      notes.push(`extraResources pattern "${entry}" is not verified (only {from, to} entries are)`);
      continue;
    }
    if (!entry || typeof entry !== 'object') continue;
    const fromText = expandBuildMacros(entry.from == null ? '.' : entry.from, macroContext);
    const toText = expandBuildMacros(entry.to == null ? '.' : entry.to, macroContext);
    const filter = entry.filter == null ? null : (Array.isArray(entry.filter) ? entry.filter : [entry.filter]).map((pattern) => expandBuildMacros(pattern, macroContext));
    if (fromText === null || toText === null || (filter && filter.includes(null))) {
      notes.push(`extraResources entry ${JSON.stringify(entry)} uses a macro this check cannot expand; not verified`);
      continue;
    }
    const source = path.resolve(projectRoot, fromText);
    let destination = path.posix.normalize(toText.replace(/\\/g, '/')).replace(/\/+$/, '');
    if (destination.startsWith('/') || destination === '..' || destination.startsWith('../')) {
      notes.push(`extraResources entry ${JSON.stringify(entry)} copies outside resources/; not verified`);
      continue;
    }
    let stat;
    try {
      stat = fs.statSync(source);
    } catch (error) {
      problems.push(`build.extraResources source "${fromText}" does not exist (electron-builder only warns and packages the app without it)`);
      continue;
    }
    const sourceRelative = path.relative(projectRoot, source).split(path.sep).join('/') || '.';
    if (stat.isFile()) {
      if (destination === '.' || destination === '') destination = path.basename(source);
      files.push({ source, sourceRelative, destination });
      continue;
    }
    if (!stat.isDirectory()) continue;
    MinimatchClass = MinimatchClass || loadMinimatchClass();
    const accept = createExtraResourceFilter(MinimatchClass, filter);
    sourceDirectories.push({ source, sourceRelative, destination });
    const visit = (relative) => {
      for (const child of fs.readdirSync(path.join(source, relative), { withFileTypes: true })) {
        const childRelative = relative ? `${relative}/${child.name}` : child.name;
        const childIsDirectory = child.isDirectory();
        if (!accept(childRelative, childIsDirectory)) continue;
        if (childIsDirectory) {
          visit(childRelative);
        } else {
          files.push({
            source: path.join(source, childRelative),
            sourceRelative: sourceRelative === '.' ? childRelative : `${sourceRelative}/${childRelative}`,
            destination: destination === '.' || destination === '' ? childRelative : `${destination}/${childRelative}`
          });
        }
      }
    };
    visit('');
  }
  return { files, sourceDirectories, problems, notes };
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

function gitOutput(projectRoot, args, exec = spawnSync, { trim = true } = {}) {
  const result = exec('git', args, { cwd: projectRoot, encoding: 'utf8', timeout: 30000, windowsHide: true });
  if (result.error || result.status !== 0) return null;
  const output = String(result.stdout || '');
  return trim ? output.trim() : output;
}

// The commit being built: the checked-out HEAD, or GITHUB_SHA when git is unavailable.
// `dirty` is true when the working tree differs from HEAD: modified, staged or
// untracked (not ignored) files, any of which can end up in the package. `changes`
// lists them as `git status --porcelain` prints them. dirty is null when unknown.
function resolveBuildCommit(projectRoot, env = process.env, exec = spawnSync) {
  const head = gitOutput(projectRoot, ['rev-parse', 'HEAD'], exec);
  if (isGitSha(head)) {
    // Untrimmed: the first porcelain column (index status) may be a space.
    const status = gitOutput(projectRoot, ['status', '--porcelain', '--untracked-files=normal'], exec, { trim: false });
    const changes = status ? status.split(/\r?\n/).filter((line) => line.trim()) : [];
    return { commit: head, dirty: status === null ? null : changes.length > 0, changes };
  }
  if (isGitSha(env.GITHUB_SHA)) {
    return { commit: env.GITHUB_SHA, dirty: null, changes: [] };
  }
  return { commit: null, dirty: null, changes: [] };
}

function readPackageBuildConfig(projectRoot) {
  const manifest = JSON.parse(fs.readFileSync(path.join(projectRoot, 'package.json'), 'utf8'));
  return manifest.build || {};
}

function summarizePaths(paths, limit = 15) {
  const shown = paths.slice(0, limit).join(', ');
  return paths.length > limit ? `${shown} and ${paths.length - limit} more` : shown;
}

// Everything the packaged resources must (not) contain. Returns { failures, notes }.
// expectedDirty (true/false) is compared with the embedded gitDirty; null skips it.
function inspectPackagedApp({
  projectRoot,
  located,
  platform,
  arch,
  pinnedVersion,
  expectedVersion,
  expectedCommit,
  expectedDirty = null,
  buildConfig = readPackageBuildConfig(projectRoot),
  env = process.env,
  exec = spawnSync
}) {
  const failures = [];
  const notes = [];
  const { resourcesDir } = located;
  const resourcePath = (relative) => path.join(resourcesDir, ...relative.split('/'));
  const existsInResources = (relative) => {
    try {
      fs.lstatSync(resourcePath(relative));
      return true;
    } catch (error) {
      return false;
    }
  };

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
    if (typeof expectedDirty === 'boolean') {
      if (packagedManifest.gitDirty !== expectedDirty) {
        failures.push(`packaged gitDirty is ${JSON.stringify(packagedManifest.gitDirty)}, expected ${expectedDirty} (the working tree ${expectedDirty ? 'has' : 'has no'} uncommitted changes)`);
      } else {
        notes.push(`embedded gitDirty ${expectedDirty}`);
      }
    }
  }

  // build-info.json, which the diagnostics export and the About panel report.
  const buildInfo = checkPackagedBuildInfo({
    text: readTextIfExists(resourcePath('build-info.json')),
    expectedVersion,
    expectedCommit,
    expectedDirty
  });
  failures.push(...buildInfo.failures);
  notes.push(...buildInfo.notes);

  // What the app reads at run time (backend, runtime manifest and its locks).
  const runtime = listRequiredRuntimeFiles(projectRoot, platform, arch);
  failures.push(...runtime.problems);
  notes.push(...runtime.notes);
  for (const relative of runtime.files) {
    if (!existsInResources(relative)) {
      failures.push(`resources/${relative} is missing (the app needs it at run time)`);
    }
  }
  if (runtime.manifestUvVersion && pinnedVersion && runtime.manifestUvVersion !== pinnedVersion) {
    failures.push(`${RUNTIME_MANIFEST} needs uv ${runtime.manifestUvVersion}, but scripts/download-uv pins ${pinnedVersion}: first-run setup would refuse the bundled uv`);
  }

  // Everything package.json's build.extraResources selects for this platform.
  const declared = expandExtraResources({ projectRoot, buildConfig, platform, arch, env });
  failures.push(...declared.problems);
  notes.push(...declared.notes);
  const missingDeclared = declared.files.filter((file) => !existsInResources(file.destination)).map((file) => `resources/${file.destination}`);
  if (missingDeclared.length) {
    failures.push(`files selected by build.extraResources are missing from the package: ${summarizePaths(missingDeclared)}`);
  }
  notes.push(`${declared.files.length - missingDeclared.length} of ${declared.files.length} files selected by build.extraResources are packaged`);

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
  RUNTIME_MANIFEST,
  adHocSignMacApp,
  canExecuteOnHost,
  createExtraResourceFilter,
  expandBuildMacros,
  expandExtraResources,
  findLockFiles,
  findPythonBytecode,
  inspectPackagedApp,
  inspectUvBinary,
  listExtraResourceEntries,
  listRequiredRuntimeFiles,
  loadMinimatchClass,
  locateUnpackedApp,
  readAsarFile,
  readPackageBuildConfig,
  readPinnedUvVersion,
  resolveBuildCommit,
  sha256File,
  verifyCodesign,
  verifyMacAppSignature,
  writeChecksumsFile
};
