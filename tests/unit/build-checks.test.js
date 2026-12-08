const test = require('node:test');
const assert = require('node:assert/strict');
const {
  artifactPrefixFromPattern,
  assessFuseFlipAfterSeal,
  classifySpctlOutput,
  describeExecutableMismatch,
  detectExecutableFormat,
  expectedExecutableFormat,
  findAsarEntry,
  formatSha256Sums,
  isGitSha,
  isInstallerFileName,
  isPythonBytecodePath,
  isUpdateMetadataFileName,
  parseAsarHeader,
  parsePinnedUvVersionFromPowerShell,
  parsePinnedUvVersionFromShell,
  parseSha256Sums,
  parseUvVersionOutput,
  readPlistString,
  uvBinaryName
} = require('../../scripts/lib/build-checks');
const { buildAsar, elf, machO, pe } = require('./fixtures/build-fixtures');

test('parsePinnedUvVersionFromShell reads the forms download-uv.sh uses', () => {
  assert.equal(parsePinnedUvVersionFromShell('set -e\nUV_VERSION="${1:-0.6.6}"\n'), '0.6.6');
  assert.equal(parsePinnedUvVersionFromShell('UV_VERSION=0.9.5\n'), '0.9.5');
  assert.equal(parsePinnedUvVersionFromShell("readonly UV_VERSION='0.9.5'\n"), '0.9.5');
  assert.equal(parsePinnedUvVersionFromShell('  DEFAULT_UV_VERSION="v0.10.1"\n'), '0.10.1');
  assert.equal(parsePinnedUvVersionFromShell('UV_VERSION="${UV_VERSION:-0.8.0}"\n'), '0.8.0');
});

test('parsePinnedUvVersionFromShell ignores comments and unpinned scripts', () => {
  assert.equal(parsePinnedUvVersionFromShell('# UV_VERSION=0.5.0 was broken\nUV_VERSION="$1"\n'), null);
  assert.equal(parsePinnedUvVersionFromShell(''), null);
  assert.equal(parsePinnedUvVersionFromShell(null), null);
});

test('parsePinnedUvVersionFromPowerShell reads param defaults and assignments', () => {
  assert.equal(parsePinnedUvVersionFromPowerShell('param(\n    [string]$UvVersion = "0.6.6"\n)'), '0.6.6');
  assert.equal(parsePinnedUvVersionFromPowerShell("$UV_VERSION = '0.9.5'"), '0.9.5');
  assert.equal(parsePinnedUvVersionFromPowerShell('$UvVersion = $args[0]'), null);
});

test('parseUvVersionOutput extracts the version', () => {
  assert.equal(parseUvVersionOutput('uv 0.6.6 (c1a0bb85e 2025-03-12)\n'), '0.6.6');
  assert.equal(parseUvVersionOutput('uv 0.9.5'), '0.9.5');
  assert.equal(parseUvVersionOutput('error: unknown'), null);
});

test('uvBinaryName and expectedExecutableFormat follow the target platform', () => {
  assert.equal(uvBinaryName('win32'), 'uv.exe');
  assert.equal(uvBinaryName('darwin'), 'uv');
  assert.equal(uvBinaryName('linux'), 'uv');
  assert.equal(expectedExecutableFormat('darwin'), 'mach-o');
  assert.equal(expectedExecutableFormat('mas'), 'mach-o');
  assert.equal(expectedExecutableFormat('win32'), 'pe');
  assert.equal(expectedExecutableFormat('linux'), 'elf');
  assert.equal(expectedExecutableFormat('aix'), null);
});

test('detectExecutableFormat recognises Mach-O, ELF and PE binaries and their architecture', () => {
  assert.deepEqual(detectExecutableFormat(machO(0x0100000c)), { format: 'mach-o', arch: 'arm64' });
  assert.deepEqual(detectExecutableFormat(machO(0x01000007)), { format: 'mach-o', arch: 'x64' });
  const fat = Buffer.alloc(32);
  fat.writeUInt32BE(0xcafebabe, 0);
  assert.deepEqual(detectExecutableFormat(fat), { format: 'mach-o', arch: 'universal' });
  assert.deepEqual(detectExecutableFormat(elf(0x3e)), { format: 'elf', arch: 'x64' });
  assert.deepEqual(detectExecutableFormat(elf(0xb7)), { format: 'elf', arch: 'arm64' });
  assert.deepEqual(detectExecutableFormat(elf(0xb7, true)), { format: 'elf', arch: 'arm64' });
  assert.deepEqual(detectExecutableFormat(pe(0x8664)), { format: 'pe', arch: 'x64' });
  assert.deepEqual(detectExecutableFormat(pe(0xaa64)), { format: 'pe', arch: 'arm64' });
});

test('detectExecutableFormat reports unknown for scripts, text and short input', () => {
  assert.equal(detectExecutableFormat(Buffer.from('#!/bin/sh\necho uv 0.6.6\n')).format, 'unknown');
  assert.equal(detectExecutableFormat(Buffer.alloc(4)).format, 'unknown');
  assert.equal(detectExecutableFormat('not a buffer').format, 'unknown');
  const truncatedPe = Buffer.alloc(0x40);
  truncatedPe[0] = 0x4d;
  truncatedPe[1] = 0x5a;
  truncatedPe.writeUInt32LE(0x1000, 0x3c);
  assert.deepEqual(detectExecutableFormat(truncatedPe), { format: 'pe', arch: 'unknown' });
});

test('describeExecutableMismatch flags the wrong platform or architecture', () => {
  assert.deepEqual(describeExecutableMismatch({ format: 'mach-o', arch: 'arm64' }, 'darwin', 'arm64'), []);
  assert.deepEqual(describeExecutableMismatch({ format: 'mach-o', arch: 'universal' }, 'darwin', 'arm64'), []);
  assert.deepEqual(describeExecutableMismatch({ format: 'pe', arch: 'x64' }, 'win32', 'x64'), []);
  assert.match(describeExecutableMismatch({ format: 'elf', arch: 'x64' }, 'darwin', 'arm64')[0], /elf file, but darwin needs mach-o/);
  assert.match(describeExecutableMismatch({ format: 'mach-o', arch: 'x64' }, 'darwin', 'arm64')[0], /built for x64/);
  assert.match(describeExecutableMismatch({ format: 'elf', arch: 'arm64' }, 'linux', 'x64')[0], /built for arm64/);
  assert.match(describeExecutableMismatch({ format: 'pe', arch: 'x64' }, 'sunos', 'x64')[0], /unsupported target/);
});

test('isPythonBytecodePath matches __pycache__ and compiled files only', () => {
  assert.equal(isPythonBytecodePath('backend/__pycache__'), true);
  assert.equal(isPythonBytecodePath('backend/__pycache__/ocr_server.cpython-311.pyc'), true);
  assert.equal(isPythonBytecodePath('runtime\\__pycache__\\setup_env.pyc'), true);
  assert.equal(isPythonBytecodePath('runtime/setup_env.pyc'), true);
  assert.equal(isPythonBytecodePath('legacy.PYO'), true);
  assert.equal(isPythonBytecodePath('backend/ocr_server.py'), false);
  assert.equal(isPythonBytecodePath('backend/native.pyd'), false);
  assert.equal(isPythonBytecodePath('docs/__pycache__notes.md'), false);
});

test('readPlistString reads string values from an XML plist', () => {
  const plist = `<?xml version="1.0"?><plist><dict>
    <key>CFBundleName</key><string>DeepSeek-OCR-2 Client</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
  </dict></plist>`;
  assert.equal(readPlistString(plist, 'LSMinimumSystemVersion'), '14.0');
  assert.equal(readPlistString(plist, 'CFBundleName'), 'DeepSeek-OCR-2 Client');
  assert.equal(readPlistString(plist, 'Missing'), null);
  assert.equal(readPlistString(null, 'LSMinimumSystemVersion'), null);
});

test('classifySpctlOutput separates the ordinary rejection from a damaged seal', () => {
  assert.equal(classifySpctlOutput('/tmp/App.app: rejected\nsource=no usable signature'), 'rejected');
  assert.equal(classifySpctlOutput('/tmp/App.app: accepted\nsource=Notarized Developer ID'), 'accepted');
  assert.equal(
    classifySpctlOutput('/tmp/App.app: code has no resources but signature indicates they must be present'),
    'damaged'
  );
  assert.equal(classifySpctlOutput('/tmp/App.app: a sealed resource is missing or invalid'), 'damaged');
  assert.equal(classifySpctlOutput('/tmp/App.app: rejected\nsource=a sealed resource is missing or invalid'), 'damaged');
  assert.equal(classifySpctlOutput('/tmp/App.app: code object is not signed at all'), 'damaged');
  assert.equal(classifySpctlOutput(''), 'unknown');
});

test('assessFuseFlipAfterSeal flags fuse configurations that would break the ad-hoc seal', () => {
  const noSigning = { CSC_IDENTITY_AUTO_DISCOVERY: 'false' };
  assert.equal(assessFuseFlipAfterSeal({}, noSigning), 'ok');
  assert.equal(assessFuseFlipAfterSeal({ electronFuses: { runAsNode: false, resetAdHocDarwinSignature: true } }, noSigning), 'ok');
  assert.equal(assessFuseFlipAfterSeal({ electronFuses: { runAsNode: false }, mac: { identity: '-' } }, noSigning), 'ok');
  assert.equal(assessFuseFlipAfterSeal({ electronFuses: { runAsNode: false } }, noSigning), 'error');
  assert.equal(assessFuseFlipAfterSeal({ electronFuses: { runAsNode: false }, mac: { identity: null } }, noSigning), 'error');
  assert.equal(assessFuseFlipAfterSeal({ electronFuses: { runAsNode: false } }, { ...noSigning, CSC_LINK: 'cert.p12' }), 'warn');
  assert.equal(assessFuseFlipAfterSeal({ electronFuses: { runAsNode: false } }, {}), 'warn');
  assert.equal(
    assessFuseFlipAfterSeal({ electronFuses: { runAsNode: false }, mac: { identity: 'Developer ID Application: X' } }, noSigning),
    'warn'
  );
});

test('artifactPrefixFromPattern expands the version and stops at the OS macro', () => {
  assert.equal(
    artifactPrefixFromPattern('DeepSeek-OCR-2-Client-${version}-${os}-${arch}.${ext}', '2.1.0'),
    'DeepSeek-OCR-2-Client-2.1.0-'
  );
  assert.throws(() => artifactPrefixFromPattern('${productName}-${version}.${ext}', '2.1.0'), /must contain/);
  assert.throws(() => artifactPrefixFromPattern('${productName}-${version}-${os}.${ext}', '2.1.0'), /unsupported macro/);
  assert.throws(() => artifactPrefixFromPattern(undefined, '2.1.0'), /must contain/);
});

test('isInstallerFileName and isUpdateMetadataFileName classify dist/ files', () => {
  for (const name of ['a.dmg', 'a.exe', 'a.deb', 'a.AppImage', 'a.tar.gz']) {
    assert.equal(isInstallerFileName(name), true, name);
  }
  for (const name of ['a.blockmap', 'latest.yml', 'builder-debug.yml', 'SHA256SUMS.txt']) {
    assert.equal(isInstallerFileName(name), false, name);
  }
  for (const name of ['a.dmg.blockmap', 'latest.yml', 'latest-mac.yml', 'latest-linux.yml', 'app-update.yml']) {
    assert.equal(isUpdateMetadataFileName(name), true, name);
  }
  for (const name of ['a.dmg', 'builder-effective-config.yaml', 'builder-debug.yml']) {
    assert.equal(isUpdateMetadataFileName(name), false, name);
  }
});

test('formatSha256Sums writes sorted bare file names that parseSha256Sums reads back', () => {
  const a = 'a'.repeat(64);
  const b = 'b'.repeat(64);
  const text = formatSha256Sums([
    { name: 'z.exe', sha256: a },
    { name: 'DeepSeek-OCR-2-Client-2.1.0-mac-arm64.dmg', sha256: b }
  ]);
  assert.equal(text, `${b}  DeepSeek-OCR-2-Client-2.1.0-mac-arm64.dmg\n${a}  z.exe\n`);
  assert.deepEqual(parseSha256Sums(text), [
    { sha256: b, name: 'DeepSeek-OCR-2-Client-2.1.0-mac-arm64.dmg' },
    { sha256: a, name: 'z.exe' }
  ]);
  assert.deepEqual(parseSha256Sums(`${a} *binary-mode.exe\r\n\n`), [{ sha256: a, name: 'binary-mode.exe' }]);
});

test('formatSha256Sums rejects paths and malformed hashes', () => {
  assert.throws(() => formatSha256Sums([{ name: 'dist/a.dmg', sha256: 'a'.repeat(64) }]), /bare file names/);
  assert.throws(() => formatSha256Sums([{ name: 'dist\\a.dmg', sha256: 'a'.repeat(64) }]), /bare file names/);
  assert.throws(() => formatSha256Sums([{ name: 'a.dmg', sha256: 'xyz' }]), /invalid sha256/);
  assert.throws(() => parseSha256Sums('not a checksum line'), /malformed/);
});

test('parseAsarHeader and findAsarEntry locate files inside an asar archive', () => {
  const archive = buildAsar({ 'package.json': '{"version":"2.1.0"}', 'lib/data-root.js': 'module.exports = {};' });
  const { header, dataOffset } = parseAsarHeader(archive);
  const entry = findAsarEntry(header, 'package.json');
  assert.equal(archive.toString('utf8', dataOffset + Number(entry.offset), dataOffset + Number(entry.offset) + entry.size), '{"version":"2.1.0"}');
  const nested = findAsarEntry(header, 'lib/data-root.js');
  assert.equal(nested.size, 'module.exports = {};'.length);
  assert.equal(findAsarEntry(header, 'lib'), null);
  assert.equal(findAsarEntry(header, 'missing.json'), null);
  assert.throws(() => parseAsarHeader(Buffer.from('not an archive at all')), /not an asar/);
});

test('isGitSha accepts only full lowercase commit ids', () => {
  assert.equal(isGitSha('bbec71261ca37345823b520c005c6958e552af80'), true);
  assert.equal(isGitSha('bbec712'), false);
  assert.equal(isGitSha('BBEC71261CA37345823B520C005C6958E552AF80'), false);
  assert.equal(isGitSha(undefined), false);
});

