const test = require('node:test');
const assert = require('node:assert/strict');
const crypto = require('crypto');
const fs = require('fs');
const os = require('os');
const path = require('path');
const {
  adHocSignMacApp,
  canExecuteOnHost,
  expandBuildMacros,
  expandExtraResources,
  findLockFiles,
  findPythonBytecode,
  inspectPackagedApp,
  inspectUvBinary,
  listRequiredRuntimeFiles,
  locateUnpackedApp,
  readAsarFile,
  readPackageBuildConfig,
  readPinnedUvVersion,
  resolveBuildCommit,
  verifyMacAppSignature,
  writeChecksumsFile
} = require('../../scripts/lib/package-inspection');
const {
  ALLOW_DIRTY_ENV,
  checkSourceState,
  listFreshFiles,
  parseDistArgs,
  removeRegeneratedOutputs,
  sourceMetadataArgs
} = require('../../scripts/dist');
const { CPU, buildAsar, elf, machO, pe } = require('./fixtures/build-fixtures');

const SHA = 'bbec71261ca37345823b520c005c6958e552af80';

function tempDir(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'deepseek-ocr-build-test-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  return dir;
}

function write(root, relative, content, mode) {
  const filePath = path.join(root, ...relative.split('/'));
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, content);
  if (mode !== undefined) fs.chmodSync(filePath, mode);
  return filePath;
}

// Fake spawnSync: maps "command first-arg" to a result.
function fakeExec(responses) {
  const calls = [];
  const exec = (command, args) => {
    calls.push([command, ...args]);
    const key = `${path.basename(command)} ${args[0]}`;
    const response = responses[key];
    if (!response) return { status: 1, stdout: '', stderr: `unexpected ${key}` };
    return { status: 0, stdout: '', stderr: '', ...response };
  };
  exec.calls = calls;
  return exec;
}

test('readPinnedUvVersion reads the shell pin, prefers the PowerShell pin for Windows and warns on drift', (t) => {
  const root = tempDir(t);
  write(root, 'scripts/download-uv.sh', 'UV_VERSION="${1:-0.9.5}"\n');
  write(root, 'scripts/download-uv.ps1', 'param([string]$UvVersion = "0.9.4")\n');
  const linux = readPinnedUvVersion(root, 'linux');
  assert.equal(linux.version, '0.9.5');
  assert.equal(linux.source, 'scripts/download-uv.sh');
  assert.match(linux.warnings[0], /0\.9\.5 but scripts\/download-uv\.ps1 pins 0\.9\.4/);
  const windows = readPinnedUvVersion(root, 'win32');
  assert.equal(windows.version, '0.9.4');
  assert.equal(windows.source, 'scripts/download-uv.ps1');
});

test('readPinnedUvVersion returns null with a warning when nothing is pinned', (t) => {
  const root = tempDir(t);
  write(root, 'scripts/download-uv.sh', 'UV_VERSION="$1"\n');
  const pin = readPinnedUvVersion(root, 'darwin');
  assert.equal(pin.version, null);
  assert.match(pin.warnings.join('\n'), /pins no uv version/);
  assert.equal(readPinnedUvVersion(tempDir(t), 'win32').version, null);
});

test('inspectUvBinary reports a missing binary with the download instructions', (t) => {
  const root = tempDir(t);
  const result = inspectUvBinary({ filePath: path.join(root, 'uv'), label: 'runtime/uv', platform: 'darwin', arch: 'arm64', pinnedVersion: '0.9.5', execute: false });
  assert.match(result.problems[0], /runtime\/uv is missing\. Run `bash scripts\/download-uv\.sh`/);
  const windows = inspectUvBinary({ filePath: path.join(root, 'uv.exe'), label: 'runtime/uv.exe', platform: 'win32', arch: 'x64', pinnedVersion: null, execute: false });
  assert.match(windows.problems[0], /download-uv\.ps1/);
});

test('inspectUvBinary rejects a binary for the wrong platform or architecture', (t) => {
  const root = tempDir(t);
  const linuxUv = write(root, 'linux-uv', elf(CPU.ELF_X64), 0o755);
  const forMac = inspectUvBinary({ filePath: linuxUv, label: 'runtime/uv', platform: 'darwin', arch: 'arm64', pinnedVersion: null, execute: false });
  assert.match(forMac.problems.join('\n'), /elf file, but darwin needs mach-o/);
  const intelUv = write(root, 'intel-uv', machO(CPU.MACHO_X64), 0o755);
  const forArm = inspectUvBinary({ filePath: intelUv, label: 'runtime/uv', platform: 'darwin', arch: 'arm64', pinnedVersion: null, execute: false });
  assert.match(forArm.problems.join('\n'), /built for x64, but the target architecture is arm64/);
  const winUv = write(root, 'uv.exe', pe(CPU.PE_X64));
  const forWin = inspectUvBinary({ filePath: winUv, label: 'runtime/uv.exe', platform: 'win32', arch: 'x64', pinnedVersion: '0.9.5', execute: false });
  assert.deepEqual(forWin.problems, []);
  assert.match(forWin.notes[0], /pe\/x64 \(not executed/);
});

test('inspectUvBinary compares the executed version with the pin', (t) => {
  const root = tempDir(t);
  const uv = write(root, 'uv', machO(CPU.MACHO_ARM64), 0o755);
  const base = { filePath: uv, label: 'runtime/uv', platform: 'darwin', arch: 'arm64', execute: true };
  const stale = inspectUvBinary({ ...base, pinnedVersion: '0.9.5', exec: fakeExec({ 'uv --version': { stdout: 'uv 0.6.6 (c1a0bb85e 2025-03-12)\n' } }) });
  assert.match(stale.problems[0], /is uv 0\.6\.6, but the pinned version is 0\.9\.5\. Run `bash scripts\/download-uv\.sh`/);
  const current = inspectUvBinary({ ...base, pinnedVersion: '0.9.5', exec: fakeExec({ 'uv --version': { stdout: 'uv 0.9.5\n' } }) });
  assert.deepEqual(current.problems, []);
  assert.match(current.notes[0], /uv 0\.9\.5 \(matches the pin\)/);
  const unpinned = inspectUvBinary({ ...base, pinnedVersion: null, exec: fakeExec({ 'uv --version': { stdout: 'uv 0.6.6\n' } }) });
  assert.match(unpinned.notes[0], /no pin to compare/);
  const broken = inspectUvBinary({ ...base, pinnedVersion: '0.9.5', exec: fakeExec({}) });
  assert.match(broken.problems[0], /--version failed/);
});

test('inspectUvBinary requires the executable bit for POSIX targets', { skip: process.platform === 'win32' }, (t) => {
  const root = tempDir(t);
  const uv = write(root, 'uv', elf(CPU.ELF_X64), 0o644);
  const result = inspectUvBinary({ filePath: uv, label: 'runtime/uv', platform: 'linux', arch: 'x64', pinnedVersion: null, execute: false });
  assert.match(result.problems.join('\n'), /runtime\/uv is not executable/);
});

test('canExecuteOnHost only runs binaries built for the host', () => {
  const host = { platform: 'darwin', arch: 'arm64' };
  assert.equal(canExecuteOnHost('darwin', 'arm64', host), true);
  assert.equal(canExecuteOnHost('mas', 'arm64', host), true);
  assert.equal(canExecuteOnHost('darwin', 'universal', host), true);
  assert.equal(canExecuteOnHost('darwin', 'x64', host), false);
  assert.equal(canExecuteOnHost('win32', 'x64', host), false);
});

test('findPythonBytecode lists __pycache__ folders and stray .pyc files once', (t) => {
  const root = tempDir(t);
  write(root, 'backend/ocr_server.py', '');
  write(root, 'backend/__pycache__/ocr_server.cpython-311.pyc', '');
  write(root, 'backend/__pycache__/mcp_server.cpython-311.pyc', '');
  write(root, 'runtime/setup_env.pyc', '');
  assert.deepEqual(findPythonBytecode(root), ['backend/__pycache__/', 'runtime/setup_env.pyc']);
  assert.deepEqual(findPythonBytecode(path.join(root, 'backend', '__pycache__', '..', '..', 'backend')), ['__pycache__/']);
});

test('findLockFiles lists *.txt locks in locks/ and requirements/locks/, not compile inputs', (t) => {
  const root = tempDir(t);
  assert.deepEqual(findLockFiles(root), []);
  write(root, 'locks/macos-arm64.txt', '');
  write(root, 'locks/cuda/linux-x64.txt', '');
  write(root, 'requirements/base.in', '');
  write(root, 'requirements/mlx-overrides.txt', '');
  write(root, 'requirements/locks/torch-cu124-linux-x64.txt', '');
  assert.deepEqual(findLockFiles(root), [
    'locks/cuda/linux-x64.txt',
    'locks/macos-arm64.txt',
    'requirements/locks/torch-cu124-linux-x64.txt'
  ]);
});

test('readAsarFile reads packed and unpacked files', (t) => {
  const root = tempDir(t);
  const asarPath = write(root, 'app.asar', buildAsar({ 'package.json': '{"version":"2.1.0"}', 'lib/a.js': 'a' }));
  assert.equal(readAsarFile(asarPath, 'package.json').toString(), '{"version":"2.1.0"}');
  assert.equal(readAsarFile(asarPath, 'lib/a.js').toString(), 'a');
  assert.equal(readAsarFile(asarPath, 'missing.json'), null);

  const header = { files: { 'native.node': { size: 3, unpacked: true } } };
  const json = Buffer.from(JSON.stringify(header));
  const padded = Buffer.alloc(Math.ceil(json.length / 4) * 4);
  json.copy(padded);
  const archive = Buffer.alloc(16 + padded.length);
  archive.writeUInt32LE(4, 0);
  archive.writeUInt32LE(8 + padded.length, 4);
  archive.writeUInt32LE(4 + padded.length, 8);
  archive.writeUInt32LE(json.length, 12);
  padded.copy(archive, 16);
  const unpackedAsar = write(root, 'unpacked/app.asar', archive);
  write(root, 'unpacked/app.asar.unpacked/native.node', 'bin');
  assert.equal(readAsarFile(unpackedAsar, 'native.node').toString(), 'bin');
});

test('locateUnpackedApp finds the freshly built app and ignores stale output', (t) => {
  const dist = tempDir(t);
  const old = new Date(Date.now() - 3600 * 1000);
  const staleAsar = write(dist, 'mac/DeepSeek-OCR-2 Client.app/Contents/Resources/app.asar', 'x');
  fs.utimesSync(staleAsar, old, old);
  const since = Date.now();
  assert.equal(locateUnpackedApp(dist, 'darwin', 'DeepSeek-OCR-2 Client', since), null);
  write(dist, 'mac-arm64/DeepSeek-OCR-2 Client.app/Contents/Resources/app.asar', 'x');
  const mac = locateUnpackedApp(dist, 'darwin', 'DeepSeek-OCR-2 Client', since);
  assert.equal(mac.name, 'mac-arm64');
  assert.equal(mac.appBundle, path.join(dist, 'mac-arm64', 'DeepSeek-OCR-2 Client.app'));
  assert.equal(mac.resourcesDir, path.join(mac.appBundle, 'Contents', 'Resources'));

  write(dist, 'win-unpacked/resources/app.asar', 'x');
  write(dist, 'linux-unpacked/resources/app.asar', 'x');
  assert.equal(locateUnpackedApp(dist, 'win32', 'ignored', since).resourcesDir, path.join(dist, 'win-unpacked', 'resources'));
  assert.equal(locateUnpackedApp(dist, 'linux', 'ignored', since).name, 'linux-unpacked');
  assert.equal(locateUnpackedApp(path.join(dist, 'missing'), 'linux', 'ignored', since), null);
});

test('resolveBuildCommit prefers git HEAD, then GITHUB_SHA', () => {
  const calls = [];
  const git = (responses) => (command, args) => {
    calls.push(args);
    return responses[args[0]] || { status: 128, stdout: '' };
  };
  assert.deepEqual(
    resolveBuildCommit('/repo', {}, git({ 'rev-parse': { status: 0, stdout: `${SHA}\n` }, status: { status: 0, stdout: '' } })),
    { commit: SHA, dirty: false, changes: [] }
  );
  // Untracked files count: an untracked backend module would ship without being in the commit.
  assert.ok(calls.some((args) => args[0] === 'status' && args.includes('--untracked-files=normal')));
  assert.deepEqual(
    resolveBuildCommit('/repo', {}, git({ 'rev-parse': { status: 0, stdout: SHA }, status: { status: 0, stdout: ' M main.js\n?? backend/new_module.py\n' } })),
    { commit: SHA, dirty: true, changes: [' M main.js', '?? backend/new_module.py'] }
  );
  assert.deepEqual(
    resolveBuildCommit('/repo', {}, git({ 'rev-parse': { status: 0, stdout: SHA } })),
    { commit: SHA, dirty: null, changes: [] }
  );
  assert.deepEqual(resolveBuildCommit('/repo', { GITHUB_SHA: SHA }, git({})), { commit: SHA, dirty: null, changes: [] });
  assert.deepEqual(resolveBuildCommit('/repo', { GITHUB_SHA: 'main' }, git({})), { commit: null, dirty: null, changes: [] });
  assert.deepEqual(
    resolveBuildCommit('/repo', {}, () => ({ error: new Error('spawn git ENOENT'), status: null })),
    { commit: null, dirty: null, changes: [] }
  );
});

test('verifyMacAppSignature requires a strict codesign pass and a non-damaged Gatekeeper verdict', () => {
  const ok = verifyMacAppSignature('/A.app', fakeExec({
    'codesign --verify': { stdout: '' },
    'spctl --assess': { status: 3, stderr: '/A.app: rejected\nsource=no usable signature' }
  }));
  assert.deepEqual(ok.problems, []);
  assert.equal(ok.spctlVerdict, 'rejected');

  const damaged = verifyMacAppSignature('/A.app', fakeExec({
    'codesign --verify': { status: 1, stderr: '/A.app: code has no resources but signature indicates they must be present' },
    'spctl --assess': { status: 3, stderr: '/A.app: code has no resources but signature indicates they must be present' }
  }));
  assert.equal(damaged.problems.length, 2);
  assert.match(damaged.problems[0], /codesign --verify --deep --strict failed/);
  assert.match(damaged.problems[1], /spctl verdict is damaged/);
});

test('adHocSignMacApp signs the whole bundle and throws when codesign fails', () => {
  const exec = fakeExec({ 'codesign --force': {} });
  adHocSignMacApp('/A.app', exec);
  assert.deepEqual(exec.calls[0], ['codesign', '--force', '--deep', '--sign', '-', '/A.app']);
  assert.throws(() => adHocSignMacApp('/A.app', fakeExec({})), /codesign --force --deep --sign - failed/);
});

// buildInfo: the text of resources/build-info.json, null for none; by default the
// record after-pack.js writes for the same version, commit and dirty flag.
function buildFakeResources(root, { platform, version = '2.1.0', commit = SHA, dirty = false, uv, buildInfo }) {
  const resources = path.join(root, 'resources');
  write(resources, 'app.asar', buildAsar({ 'package.json': JSON.stringify({ version, gitCommit: commit, gitDirty: dirty }) }));
  const buildInfoText = buildInfo === undefined
    ? `${JSON.stringify({ schema: 1, version, gitCommit: commit, gitDirty: dirty }, null, 2)}\n`
    : buildInfo;
  if (buildInfoText !== null) {
    write(resources, 'build-info.json', buildInfoText);
  }
  for (const file of ['backend/__init__.py', 'backend/ocr_server.py', 'backend/mcp_server.py']) {
    write(resources, file, '');
  }
  write(resources, platform === 'win32' ? 'runtime/uv.exe' : 'runtime/uv', uv, 0o755);
  return { name: 'linux-unpacked', dir: root, appBundle: null, resourcesDir: resources };
}

test('inspectPackagedApp accepts a clean package', (t) => {
  const project = tempDir(t);
  const located = buildFakeResources(tempDir(t), { platform: 'linux', uv: elf(CPU.ELF_ARM64) });
  const { failures, notes } = inspectPackagedApp({
    projectRoot: project,
    located,
    platform: 'linux',
    arch: 'arm64',
    pinnedVersion: '0.9.5',
    expectedVersion: '2.1.0',
    expectedCommit: SHA,
    expectedDirty: false,
    buildConfig: {},
    exec: fakeExec({ 'uv --version': { stdout: 'uv 0.9.5' } })
  });
  assert.deepEqual(failures, []);
  assert.ok(notes.some((note) => note.includes(`embedded gitCommit ${SHA}`)));
  assert.ok(notes.includes(`resources/build-info.json: version 2.1.0, gitCommit ${SHA}, gitDirty false`));
});

test('inspectPackagedApp reports every packaging defect', (t) => {
  const project = tempDir(t);
  write(project, 'locks/linux-x64.txt', '');
  const located = buildFakeResources(tempDir(t), { platform: 'linux', version: '2.0.2', commit: 'abc', uv: machO(CPU.MACHO_ARM64) });
  write(located.resourcesDir, 'runtime/uv.exe', pe(CPU.PE_X64));
  write(located.resourcesDir, 'backend/__pycache__/ocr_server.cpython-311.pyc', '');
  write(located.resourcesDir, 'app-update.yml', '');
  fs.rmSync(path.join(located.resourcesDir, 'backend', 'mcp_server.py'));
  const { failures } = inspectPackagedApp({
    projectRoot: project,
    located,
    platform: 'linux',
    arch: 'x64',
    pinnedVersion: '0.9.5',
    expectedVersion: '2.1.0',
    expectedCommit: SHA,
    expectedDirty: false,
    buildConfig: {},
    exec: fakeExec({})
  });
  const text = failures.join('\n');
  assert.match(text, /packaged version is 2\.0\.2, expected 2\.1\.0/);
  assert.match(text, /packaged gitCommit is abc, expected HEAD/);
  assert.match(text, /resources\/build-info\.json records version "2\.0\.2", expected 2\.1\.0/);
  assert.match(text, /resources\/build-info\.json records gitCommit "abc", expected HEAD/);
  assert.match(text, /resources\/backend\/mcp_server\.py is missing/);
  assert.match(text, /resources\/locks\/linux-x64\.txt is missing \(the app needs it at run time\)/);
  assert.match(text, /mach-o file, but linux needs elf/);
  assert.match(text, /runtime\/uv\.exe belongs to another platform/);
  assert.match(text, /Python bytecode must not ship .*backend\/__pycache__\//);
  assert.match(text, /update metadata must not ship .*app-update\.yml/);
});

test('inspectPackagedApp checks the macOS minimum version and the seal', { skip: process.platform !== 'darwin' }, (t) => {
  const project = tempDir(t);
  const root = tempDir(t);
  const appBundle = path.join(root, 'DeepSeek-OCR-2 Client.app');
  const located = buildFakeResources(path.join(appBundle, 'Contents'), { platform: 'darwin', uv: machO(CPU.MACHO_ARM64) });
  located.appBundle = appBundle;
  write(appBundle, 'Contents/Info.plist', '<plist><dict><key>LSMinimumSystemVersion</key><string>10.13</string></dict></plist>');
  const exec = fakeExec({
    'uv --version': { stdout: 'uv 0.9.5' },
    'codesign --verify': { status: 1, stderr: 'a sealed resource is missing or invalid' },
    'spctl --assess': { status: 3, stderr: `${appBundle}: a sealed resource is missing or invalid` }
  });
  const { failures } = inspectPackagedApp({
    projectRoot: project,
    located,
    platform: 'darwin',
    arch: 'arm64',
    pinnedVersion: '0.9.5',
    expectedVersion: '2.1.0',
    expectedCommit: SHA,
    buildConfig: {},
    exec
  });
  const text = failures.join('\n');
  assert.match(text, /LSMinimumSystemVersion is 10\.13, expected 14\.0/);
  assert.match(text, /codesign --verify --deep --strict failed/);
  assert.match(text, /spctl verdict is damaged/);
});

test('writeChecksumsFile hashes installers with bare names', async (t) => {
  const dist = tempDir(t);
  write(dist, 'b.exe', 'windows');
  write(dist, 'a.dmg', 'mac');
  const output = await writeChecksumsFile(dist, ['b.exe', 'a.dmg']);
  const sha = (text) => crypto.createHash('sha256').update(text).digest('hex');
  assert.equal(fs.readFileSync(output, 'utf8'), `${sha('mac')}  a.dmg\n${sha('windows')}  b.exe\n`);
});

test('parseDistArgs needs exactly one platform and refuses to publish', () => {
  assert.deepEqual(parseDistArgs(['--mac', '--dir']), { platform: 'darwin', isDir: true, builderArgs: ['--mac', '--dir'] });
  assert.equal(parseDistArgs(['--linux', 'deb']).platform, 'linux');
  assert.equal(parseDistArgs(['-w']).platform, 'win32');
  assert.throws(() => parseDistArgs([]), /exactly one/);
  assert.throws(() => parseDistArgs(['--mac', '--win']), /exactly one/);
  assert.throws(() => parseDistArgs(['--mac', '--publish', 'always']), /never publishes/);
  assert.throws(() => parseDistArgs(['--mac', '--publish=onTag']), /never publishes/);
});

test('removeRegeneratedOutputs keeps older releases, other platforms and folders', (t) => {
  const dist = tempDir(t);
  for (const name of [
    'DeepSeek-OCR-2-Client-2.1.0-mac-arm64.dmg',
    'DeepSeek-OCR-2-Client-2.1.0-win-x64.exe',
    'SHA256SUMS.txt',
    'DeepSeek-OCR-2-Client-2.0.2-arm64.dmg',
    'DeepSeek-OCR-2 Client-1.0.0-arm64.dmg',
    'notes.txt'
  ]) {
    write(dist, name, 'x');
  }
  write(dist, 'DeepSeek-OCR-2-Client-2.1.0-folder/keep.txt', 'x');
  write(dist, 'DeepSeek-OCR-2-Client-2.1.0-mac-folder/keep.txt', 'x');
  const removed = removeRegeneratedOutputs(dist, 'DeepSeek-OCR-2-Client-2.1.0-mac-', () => {});
  assert.deepEqual(removed.sort(), ['DeepSeek-OCR-2-Client-2.1.0-mac-arm64.dmg', 'SHA256SUMS.txt']);
  assert.deepEqual(fs.readdirSync(dist).sort(), [
    'DeepSeek-OCR-2 Client-1.0.0-arm64.dmg',
    'DeepSeek-OCR-2-Client-2.0.2-arm64.dmg',
    'DeepSeek-OCR-2-Client-2.1.0-folder',
    'DeepSeek-OCR-2-Client-2.1.0-mac-folder',
    'DeepSeek-OCR-2-Client-2.1.0-win-x64.exe',
    'notes.txt'
  ]);
  assert.deepEqual(removeRegeneratedOutputs(path.join(dist, 'missing'), 'x-', () => {}), []);
});

test('listFreshFiles lists only files written since the build started', (t) => {
  const dist = tempDir(t);
  const old = new Date(Date.now() - 3600 * 1000);
  fs.utimesSync(write(dist, 'old.dmg', 'x'), old, old);
  const since = Date.now();
  write(dist, 'new.dmg', 'x');
  fs.mkdirSync(path.join(dist, 'mac-arm64'));
  assert.deepEqual(listFreshFiles(dist, since), ['new.dmg']);
  assert.deepEqual(listFreshFiles(path.join(dist, 'missing'), since), []);
});

// ---- What the package must contain: runtime needs and build.extraResources ----

const REPO_ROOT = path.resolve(__dirname, '..', '..');

// The layout WS-5's managed runtime uses: a manifest naming one hash lock per
// runtime target, next to compile-time inputs that do not ship.
const RUNTIME_MANIFEST = {
  schema: 1,
  uv_version: '0.9.5',
  targets: [
    { id: 'mlx', platform: 'darwin', arch: 'arm64', lock: 'locks/mlx-macos-arm64.txt' },
    { id: 'cuda-cu124', platform: 'win32', arch: 'x64', lock: 'locks/torch-cu124-windows-x64.txt' },
    { id: 'cuda-cu124', platform: 'linux', arch: 'x64', lock: 'locks/torch-cu124-linux-x64.txt' },
    { id: 'cuda-cu128', platform: 'linux', arch: 'x64', lock: 'locks/torch-cu128-linux-x64.txt' }
  ]
};
const REQUIREMENTS_ENTRY = { from: 'requirements', to: 'requirements', filter: ['runtime.json', 'locks/*.txt'] };

function writeRuntimeTree(root, manifest = RUNTIME_MANIFEST) {
  write(root, 'requirements/runtime.json', JSON.stringify(manifest));
  const others = ['base.in', 'mlx.in', 'mlx-overrides.txt', 'README.md', 'locks/base-universal.txt'];
  for (const name of [...others, ...manifest.targets.map((target) => target.lock)]) {
    write(root, `requirements/${name}`, 'x');
  }
}

function writeBackendTree(root) {
  for (const file of ['backend/__init__.py', 'backend/ocr_server.py', 'backend/mcp_server.py', 'backend/engine/model_store.py']) {
    write(root, file, '# source\n');
  }
}

const destinations = (expanded) => expanded.files.map((file) => file.destination).sort();

test('listRequiredRuntimeFiles requires the manifest and this platform\'s locks, not compile inputs', (t) => {
  const bare = tempDir(t);
  assert.deepEqual(listRequiredRuntimeFiles(bare, 'darwin', 'arm64').files, ['backend/__init__.py', 'backend/ocr_server.py', 'backend/mcp_server.py']);

  const root = tempDir(t);
  writeRuntimeTree(root);
  const mac = listRequiredRuntimeFiles(root, 'darwin', 'arm64');
  assert.deepEqual(mac.problems, []);
  assert.equal(mac.manifestUvVersion, '0.9.5');
  assert.deepEqual(mac.files.slice(3), ['requirements/runtime.json', 'requirements/locks/mlx-macos-arm64.txt']);
  assert.deepEqual(listRequiredRuntimeFiles(root, 'linux', 'x64').files.slice(3), [
    'requirements/runtime.json',
    'requirements/locks/torch-cu124-linux-x64.txt',
    'requirements/locks/torch-cu128-linux-x64.txt'
  ]);
  assert.deepEqual(listRequiredRuntimeFiles(root, 'win32', 'x64').files.slice(3), ['requirements/runtime.json', 'requirements/locks/torch-cu124-windows-x64.txt']);
  for (const platform of ['darwin', 'win32', 'linux']) {
    const files = listRequiredRuntimeFiles(root, platform, platform === 'darwin' ? 'arm64' : 'x64').files;
    assert.ok(!files.includes('requirements.txt'));
    assert.ok(!files.some((file) => /mlx-overrides|\.in$|base-universal/.test(file)), files.join(', '));
  }
  assert.match(listRequiredRuntimeFiles(root, 'linux', 'arm64').problems[0], /no runtime target for linux-arm64/);
});

test('listRequiredRuntimeFiles reports an unreadable manifest and unsafe lock paths', (t) => {
  const broken = tempDir(t);
  write(broken, 'requirements/runtime.json', '{ not json');
  assert.match(listRequiredRuntimeFiles(broken, 'darwin', 'arm64').problems[0], /requirements\/runtime\.json is not valid JSON/);

  const noTargets = tempDir(t);
  write(noTargets, 'requirements/runtime.json', JSON.stringify({ schema: 2 }));
  assert.match(listRequiredRuntimeFiles(noTargets, 'darwin', 'arm64').problems[0], /has no "targets" list/);

  const escaping = tempDir(t);
  writeRuntimeTree(escaping, { schema: 1, targets: [{ id: 'mlx', platform: 'darwin', arch: 'arm64', lock: '../../etc/passwd' }] });
  assert.match(listRequiredRuntimeFiles(escaping, 'darwin', 'arm64').problems[0], /invalid lock path/);

  const legacy = tempDir(t);
  write(legacy, 'locks/macos-arm64.txt', '');
  const fallback = listRequiredRuntimeFiles(legacy, 'darwin', 'arm64');
  assert.deepEqual(fallback.files.slice(3), ['locks/macos-arm64.txt']);
  assert.match(fallback.notes[0], /requiring every lock/);
});

test('expandExtraResources lists what WS-5\'s requirements filter ships, per platform', (t) => {
  const root = tempDir(t);
  writeBackendTree(root);
  writeRuntimeTree(root);
  write(root, 'README.md', 'readme');
  write(root, 'runtime/uv', 'mac/linux uv', 0o755);
  write(root, 'runtime/uv.exe', 'windows uv');
  write(root, 'runtime/README.md', 'not shipped');
  const buildConfig = {
    extraResources: [{ from: 'backend', to: 'backend', filter: ['**/*'] }, REQUIREMENTS_ENTRY, { from: 'README.md', to: 'README.md' }],
    mac: { extraResources: [{ from: 'runtime/uv', to: 'runtime/uv' }] },
    win: { extraResources: [{ from: 'runtime/uv.exe', to: 'runtime/uv.exe' }] }
  };
  const mac = expandExtraResources({ projectRoot: root, buildConfig, platform: 'darwin', arch: 'arm64' });
  assert.deepEqual(mac.problems, []);
  assert.deepEqual(destinations(mac), [
    'README.md',
    'backend/__init__.py',
    'backend/engine/model_store.py',
    'backend/mcp_server.py',
    'backend/ocr_server.py',
    'requirements/locks/base-universal.txt',
    'requirements/locks/mlx-macos-arm64.txt',
    'requirements/locks/torch-cu124-linux-x64.txt',
    'requirements/locks/torch-cu124-windows-x64.txt',
    'requirements/locks/torch-cu128-linux-x64.txt',
    'requirements/runtime.json',
    'runtime/uv'
  ]);
  assert.deepEqual(mac.sourceDirectories.map((directory) => directory.sourceRelative), ['backend', 'requirements']);
  const windows = destinations(expandExtraResources({ projectRoot: root, buildConfig, platform: 'win32', arch: 'x64' }));
  assert.ok(windows.includes('runtime/uv.exe') && !windows.includes('runtime/uv'));
  const linux = destinations(expandExtraResources({ projectRoot: root, buildConfig, platform: 'linux', arch: 'x64' }));
  assert.ok(!linux.some((file) => file.startsWith('runtime/')));
});

test('expandExtraResources reports sources electron-builder would silently skip', (t) => {
  const root = tempDir(t);
  const expanded = expandExtraResources({
    projectRoot: root,
    buildConfig: { mac: { extraResources: [{ from: 'runtime/uv', to: 'runtime/uv' }, 'docs/**'] } },
    platform: 'darwin',
    arch: 'arm64'
  });
  assert.match(expanded.problems[0], /source "runtime\/uv" does not exist \(electron-builder only warns/);
  assert.match(expanded.notes[0], /pattern "docs\/\*\*" is not verified/);
});

test('expandExtraResources follows electron-builder\'s filter rules', (t) => {
  const root = tempDir(t);
  write(root, 'data/a.txt', 'x');
  write(root, 'data/__pycache__/a.pyc', 'x');
  write(root, 'data/sub/__pycache__/b.pyc', 'x');
  write(root, 'data/sub/b.txt', 'x');
  write(root, 'data/locks/x/y.txt', 'x');
  write(root, 'data/node_modules/m/index.js', 'x');
  write(root, 'native/x64/lib.so', 'x');
  const expand = (filter) =>
    destinations(expandExtraResources({ projectRoot: root, buildConfig: { extraResources: [{ from: 'data', to: 'out', filter }] }, platform: 'linux', arch: 'x64' }));
  // A directory-level exclusion keeps everything below it out, at any depth.
  assert.deepEqual(expand(['**/*', '!**/__pycache__', '!**/node_modules']), ['out/a.txt', 'out/locks/x/y.txt', 'out/sub/b.txt']);
  // Only exclusions: "**/*" comes first.
  assert.deepEqual(expand(['!**/*.pyc', '!node_modules{,/**/*}']), ['out/a.txt', 'out/locks/x/y.txt', 'out/sub/b.txt']);
  // A pattern without a dot or glob magic also takes everything below it.
  assert.deepEqual(expand(['locks']), ['out/locks/x/y.txt']);
  // A single-level glob does not reach into subfolders.
  assert.deepEqual(expand(['*.txt']), ['out/a.txt']);
  // Macros in paths, as electron-builder expands them.
  const native = expandExtraResources({
    projectRoot: root,
    buildConfig: { extraResources: [{ from: 'native/${arch}', to: '${os}/lib' }] },
    platform: 'linux',
    arch: 'x64'
  });
  assert.deepEqual(destinations(native), ['linux/lib/lib.so']);
  assert.equal(expandBuildMacros('${os}-${arch}-${platform}', { platform: 'win32', arch: 'x64', env: {} }), 'win-x64-win32');
  assert.equal(expandBuildMacros('${productName}', { platform: 'darwin', arch: 'arm64', env: {} }), null);
  const unknown = expandExtraResources({
    projectRoot: root,
    buildConfig: { extraResources: [{ from: 'data', to: '${productName}' }] },
    platform: 'linux',
    arch: 'x64'
  });
  assert.deepEqual(unknown.files, []);
  assert.match(unknown.notes[0], /macro this check cannot expand/);
});

test('package.json keeps Python bytecode out of every packaged folder, at any depth', (t) => {
  const root = tempDir(t);
  writeBackendTree(root);
  for (const file of [
    'backend/__pycache__/ocr_server.cpython-311.pyc',
    'backend/engine/__pycache__/model_store.cpython-312.pyc',
    'backend/stale.pyc',
    'backend/engine/legacy.pyo'
  ]) {
    write(root, file, 'bytecode');
  }
  write(root, 'README.md', 'readme');
  write(root, 'runtime/uv', 'uv', 0o755);
  write(root, 'runtime/uv.exe', 'uv');
  write(root, 'requirements.txt', 'flask');
  const buildConfig = readPackageBuildConfig(REPO_ROOT);
  for (const [platform, arch] of [['darwin', 'arm64'], ['win32', 'x64'], ['linux', 'x64']]) {
    const expanded = expandExtraResources({ projectRoot: root, buildConfig, platform, arch });
    const files = destinations(expanded);
    assert.deepEqual(files.filter((file) => /__pycache__|\.py[co]$/.test(file)), [], `${platform}: ${files.join(', ')}`);
    assert.ok(files.includes('backend/engine/model_store.py'), `${platform} must ship nested sources`);
  }
});

function inspectFake({ project, located, platform = 'linux', arch = 'x64', buildConfig, pinnedVersion = '0.9.5', expectedDirty = false }) {
  return inspectPackagedApp({
    projectRoot: project,
    located,
    platform,
    arch,
    pinnedVersion,
    expectedVersion: '2.1.0',
    expectedCommit: SHA,
    expectedDirty,
    buildConfig,
    exec: fakeExec({ 'uv --version': { stdout: `uv ${pinnedVersion}` } })
  });
}

test('inspectPackagedApp accepts the runtime-manifest layout without requirements.txt', (t) => {
  const project = tempDir(t);
  writeBackendTree(project);
  writeRuntimeTree(project);
  const buildConfig = { extraResources: [REQUIREMENTS_ENTRY] };
  const located = buildFakeResources(tempDir(t), { platform: 'linux', uv: elf(CPU.ELF_X64) });
  for (const file of ['runtime.json', 'locks/base-universal.txt', ...RUNTIME_MANIFEST.targets.map((target) => target.lock)]) {
    write(located.resourcesDir, `requirements/${file}`, 'x');
  }
  const { failures, notes } = inspectFake({ project, located, buildConfig });
  assert.deepEqual(failures, []);
  assert.ok(notes.includes('6 of 6 files selected by build.extraResources are packaged'), notes.join('\n'));
});

test('inspectPackagedApp fails a build that dropped the runtime manifest, a lock or a declared file', (t) => {
  const project = tempDir(t);
  writeBackendTree(project);
  writeRuntimeTree(project);
  write(project, 'README.md', 'readme');
  // The requirements entry was lost (for example in a merge): only README.md is declared.
  const located = buildFakeResources(tempDir(t), { platform: 'darwin', uv: machO(CPU.MACHO_ARM64) });
  const { failures } = inspectFake({ project, located, platform: 'darwin', arch: 'arm64', buildConfig: { extraResources: [{ from: 'README.md', to: 'README.md' }] } });
  const text = failures.join('\n');
  assert.match(text, /resources\/requirements\/runtime\.json is missing \(the app needs it at run time\)/);
  assert.match(text, /resources\/requirements\/locks\/mlx-macos-arm64\.txt is missing/);
  assert.match(text, /files selected by build\.extraResources are missing from the package: resources\/README\.md/);
  assert.doesNotMatch(text, /requirements\.txt|mlx-overrides|torch-cu/);
});

test('inspectPackagedApp fails when the runtime manifest needs another uv than the build pins', (t) => {
  const project = tempDir(t);
  writeRuntimeTree(project, { ...RUNTIME_MANIFEST, uv_version: '0.13.13' });
  const located = buildFakeResources(tempDir(t), { platform: 'linux', uv: elf(CPU.ELF_X64) });
  write(located.resourcesDir, 'requirements/runtime.json', '{}');
  write(located.resourcesDir, 'requirements/locks/torch-cu124-linux-x64.txt', 'x');
  write(located.resourcesDir, 'requirements/locks/torch-cu128-linux-x64.txt', 'x');
  const { failures } = inspectFake({ project, located, buildConfig: {} });
  assert.deepEqual(failures, ['requirements/runtime.json needs uv 0.13.13, but scripts/download-uv pins 0.9.5: first-run setup would refuse the bundled uv']);
});

test('inspectPackagedApp compares the embedded gitDirty with the working tree', (t) => {
  const project = tempDir(t);
  const located = buildFakeResources(tempDir(t), { platform: 'linux', dirty: true, uv: elf(CPU.ELF_X64) });
  assert.match(inspectFake({ project, located, buildConfig: {}, expectedDirty: false }).failures.join('\n'), /packaged gitDirty is true, expected false/);
  assert.deepEqual(inspectFake({ project, located, buildConfig: {}, expectedDirty: true }).failures, []);
  assert.deepEqual(inspectFake({ project, located, buildConfig: {}, expectedDirty: null }).failures, []);
  const unrecorded = buildFakeResources(tempDir(t), { platform: 'linux', uv: elf(CPU.ELF_X64) });
  write(unrecorded.resourcesDir, 'app.asar', buildAsar({ 'package.json': JSON.stringify({ version: '2.1.0', gitCommit: SHA }) }));
  assert.match(inspectFake({ project, located: unrecorded, buildConfig: {}, expectedDirty: false }).failures.join('\n'), /packaged gitDirty is undefined, expected false/);
});

test('inspectPackagedApp requires a build-info.json that matches the build', (t) => {
  const project = tempDir(t);
  const inspect = (options, expectedDirty = false) => inspectFake({
    project,
    located: buildFakeResources(tempDir(t), { platform: 'linux', uv: elf(CPU.ELF_X64), ...options }),
    buildConfig: {},
    expectedDirty
  }).failures.join('\n');

  assert.equal(inspect({}), '');
  assert.match(inspect({ buildInfo: null }), /resources\/build-info\.json is missing/);
  assert.match(inspect({ buildInfo: '{"schema": 1,' }), /resources\/build-info\.json is not valid JSON/);
  assert.match(inspect({ buildInfo: '[]' }), /resources\/build-info\.json is not a JSON object/);
  const record = (fields) => JSON.stringify({ schema: 1, version: '2.1.0', gitCommit: SHA, gitDirty: false, ...fields });
  assert.match(inspect({ buildInfo: record({ schema: 2 }) }), /build-info\.json has schema 2, expected 1/);
  assert.match(inspect({ buildInfo: record({ version: '2.0.2' }) }), /build-info\.json records version "2\.0\.2", expected 2\.1\.0/);
  assert.match(inspect({ buildInfo: record({ gitCommit: null }) }), /build-info\.json records gitCommit null, expected HEAD/);
  // A dirty build (DEEPSEEK_OCR_ALLOW_DIRTY_BUILD=1, or a --dir build) must say so.
  assert.match(inspect({ buildInfo: record({ gitDirty: false }) }, true), /build-info\.json records gitDirty false, expected true/);
  assert.match(inspect({ buildInfo: record({ gitDirty: 'true' }) }, true), /build-info\.json records gitDirty "true", expected true/);
  assert.equal(inspect({ dirty: true }, true), '');
});

test('checkSourceState refuses installers from a dirty tree unless explicitly allowed', () => {
  const dirty = { commit: SHA, dirty: true, changes: [' M main.js', '?? backend/new_module.py'] };
  const refusal = checkSourceState({ isDir: false, ...dirty }, {});
  assert.match(refusal, new RegExp(`would claim commit ${SHA}`));
  assert.match(refusal, /\?\? backend\/new_module\.py/);
  assert.match(refusal, new RegExp(`${ALLOW_DIRTY_ENV}=1`));
  assert.equal(checkSourceState({ isDir: false, ...dirty }, { [ALLOW_DIRTY_ENV]: '1' }), null);
  assert.equal(checkSourceState({ isDir: true, ...dirty }, {}), null);
  assert.equal(checkSourceState({ isDir: false, commit: SHA, dirty: false, changes: [] }, {}), null);
  assert.equal(checkSourceState({ isDir: false, commit: SHA, dirty: null, changes: [] }, {}), null);
  const many = { commit: SHA, dirty: true, changes: Array.from({ length: 13 }, (_, index) => `?? f${index}`) };
  assert.match(checkSourceState({ isDir: false, ...many }, {}), /\.\.\. and 3 more/);
});

// The Windows release runner checks out with core.autocrlf=true. A file committed
// with CRLF (or mixed) line endings would then show as modified, and dist.js would
// refuse to build the installer from a "dirty" tree.
test('no tracked text file is stored with CRLF line endings', (t) => {
  const result = require('child_process').spawnSync('git', ['ls-files', '--eol'], { cwd: REPO_ROOT, encoding: 'utf8' });
  if (result.status !== 0) {
    t.skip('not a git checkout');
    return;
  }
  const offenders = result.stdout
    .split('\n')
    .filter((line) => /^i\/(crlf|mixed)\s/.test(line))
    .map((line) => line.split('\t').pop());
  assert.deepEqual(offenders, [], 'Store these files with LF line endings');
});

test('sourceMetadataArgs records the commit and whether the tree was dirty', () => {
  assert.deepEqual(sourceMetadataArgs(SHA, false), [`-c.extraMetadata.gitCommit=${SHA}`, '-c.extraMetadata.gitDirty=false']);
  assert.deepEqual(sourceMetadataArgs(SHA, true), [`-c.extraMetadata.gitCommit=${SHA}`, '-c.extraMetadata.gitDirty=true']);
  assert.deepEqual(sourceMetadataArgs(SHA, null), [`-c.extraMetadata.gitCommit=${SHA}`]);
  assert.deepEqual(sourceMetadataArgs(null, true), []);
});
