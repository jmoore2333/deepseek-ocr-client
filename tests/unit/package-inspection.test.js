const test = require('node:test');
const assert = require('node:assert/strict');
const crypto = require('crypto');
const fs = require('fs');
const os = require('os');
const path = require('path');
const {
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
  verifyMacAppSignature,
  writeChecksumsFile
} = require('../../scripts/lib/package-inspection');
const { listFreshFiles, parseDistArgs, removeRegeneratedOutputs } = require('../../scripts/dist');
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

test('findLockFiles lists *.txt lock files only when locks/ or requirements/ exist', (t) => {
  const root = tempDir(t);
  assert.deepEqual(findLockFiles(root), []);
  write(root, 'locks/macos-arm64.txt', '');
  write(root, 'locks/cuda/linux-x64.txt', '');
  write(root, 'requirements/base.in', '');
  write(root, 'requirements/base.txt', '');
  assert.deepEqual(findLockFiles(root), ['locks/cuda/linux-x64.txt', 'locks/macos-arm64.txt', 'requirements/base.txt']);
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
  const git = (responses) => (command, args) => responses[args[0]] || { status: 128, stdout: '' };
  assert.deepEqual(
    resolveBuildCommit('/repo', {}, git({ 'rev-parse': { status: 0, stdout: `${SHA}\n` }, status: { status: 0, stdout: '' } })),
    { commit: SHA, dirty: false }
  );
  assert.deepEqual(
    resolveBuildCommit('/repo', {}, git({ 'rev-parse': { status: 0, stdout: SHA }, status: { status: 0, stdout: ' M main.js\n' } })),
    { commit: SHA, dirty: true }
  );
  assert.deepEqual(resolveBuildCommit('/repo', { GITHUB_SHA: SHA }, git({})), { commit: SHA, dirty: null });
  assert.deepEqual(resolveBuildCommit('/repo', { GITHUB_SHA: 'main' }, git({})), { commit: null, dirty: null });
  assert.deepEqual(
    resolveBuildCommit('/repo', {}, () => ({ error: new Error('spawn git ENOENT'), status: null })),
    { commit: null, dirty: null }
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

function buildFakeResources(root, { platform, version = '2.1.0', commit = SHA, uv }) {
  const resources = path.join(root, 'resources');
  write(resources, 'app.asar', buildAsar({ 'package.json': JSON.stringify({ version, gitCommit: commit }) }));
  for (const file of ['backend/__init__.py', 'backend/ocr_server.py', 'backend/mcp_server.py', 'requirements.txt']) {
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
    exec: fakeExec({ 'uv --version': { stdout: 'uv 0.9.5' } })
  });
  assert.deepEqual(failures, []);
  assert.ok(notes.some((note) => note.includes(`embedded gitCommit ${SHA}`)));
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
    exec: fakeExec({})
  });
  const text = failures.join('\n');
  assert.match(text, /packaged version is 2\.0\.2, expected 2\.1\.0/);
  assert.match(text, /packaged gitCommit is abc, expected HEAD/);
  assert.match(text, /resources\/backend\/mcp_server\.py is missing/);
  assert.match(text, /lock file resources\/locks\/linux-x64\.txt is missing/);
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
