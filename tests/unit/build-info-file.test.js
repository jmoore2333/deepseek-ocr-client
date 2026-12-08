'use strict';

// build-info.json at build time: what the afterPack hook writes into the packaged
// resources folder, and what the build smoke tests accept.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');

const afterPack = require('../../scripts/after-pack');
const { checkPackagedBuildInfo, resolvePackSource, writePackagedBuildInfo } = require('../../scripts/lib/build-info-file');
const { parseBuildInfo, resolveBuildInfo } = require('../../lib/build-info');

const SHA = 'bbec71261ca37345823b520c005c6958e552af80';

function tempDir(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'build-info-file-test-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  return dir;
}

// The parts of electron-builder's afterPack context the hook uses, for a
// Windows or Linux build (resources/ next to the executable).
function fakeContext(appOutDir, { platform = 'linux', version = '2.1.0', extraMetadata } = {}) {
  fs.mkdirSync(path.join(appOutDir, 'resources'), { recursive: true });
  return {
    appOutDir,
    electronPlatformName: platform,
    packager: {
      projectDir: '/project',
      appInfo: { version, productFilename: 'DeepSeek-OCR-2 Client' },
      config: extraMetadata === undefined ? {} : { extraMetadata },
      getResourcesDir: (outDir) => path.join(outDir, 'resources')
    }
  };
}

function readWritten(appOutDir) {
  return JSON.parse(fs.readFileSync(path.join(appOutDir, 'resources', 'build-info.json'), 'utf8'));
}

function refuseResolve() {
  throw new Error('dist.js already recorded the source; the checkout must not be asked again');
}

test('the source comes from dist.js when it recorded one, else from the checkout', () => {
  // electron-builder coerces -c.extraMetadata.gitDirty=true to a boolean.
  assert.deepEqual(resolvePackSource({ config: { extraMetadata: { gitCommit: SHA, gitDirty: true } } }, refuseResolve),
    { gitCommit: SHA, gitDirty: true });
  const asked = [];
  const resolveSource = (projectDir) => {
    asked.push(projectDir);
    return { commit: SHA, dirty: false, changes: [] };
  };
  assert.deepEqual(resolvePackSource({ projectDir: '/project', config: {} }, resolveSource), { gitCommit: SHA, gitDirty: false });
  assert.deepEqual(resolvePackSource({ projectDir: '/project', config: { extraMetadata: { name: 'x' } } }, resolveSource),
    { gitCommit: SHA, gitDirty: false });
  assert.deepEqual(asked, ['/project', '/project']);
});

test('writePackagedBuildInfo writes the record the app reads', async (t) => {
  const appOutDir = tempDir(t);
  const context = fakeContext(appOutDir, { extraMetadata: { gitCommit: SHA, gitDirty: false } });
  const { filePath, info } = writePackagedBuildInfo(context, { resolveSource: refuseResolve });
  assert.equal(filePath, path.join(appOutDir, 'resources', 'build-info.json'));
  assert.deepEqual(info, { schema: 1, version: '2.1.0', gitCommit: SHA, gitDirty: false });
  assert.deepEqual(readWritten(appOutDir), info);

  const text = fs.readFileSync(filePath, 'utf8');
  assert.deepEqual(parseBuildInfo(text, '2.1.0'), { gitCommit: SHA, gitDirty: false });
  assert.deepEqual(checkPackagedBuildInfo({ text, expectedVersion: '2.1.0', expectedCommit: SHA, expectedDirty: false }).failures, []);
  // What a packaged app reports from that resources folder.
  assert.deepEqual(await resolveBuildInfo({
    isPackaged: true,
    version: '2.1.0',
    resourcesPath: path.dirname(filePath),
    packageJson: { version: '2.1.0' }
  }), { version: '2.1.0', gitCommit: SHA, gitDirty: false });
});

test('a dirty build records gitDirty true, and a build without git records nulls', (t) => {
  const dirtyOut = tempDir(t);
  writePackagedBuildInfo(fakeContext(dirtyOut, { extraMetadata: { gitCommit: SHA, gitDirty: true } }), { resolveSource: refuseResolve });
  assert.deepEqual(readWritten(dirtyOut), { schema: 1, version: '2.1.0', gitCommit: SHA, gitDirty: true });

  const noGitOut = tempDir(t);
  writePackagedBuildInfo(fakeContext(noGitOut), { resolveSource: () => ({ commit: null, dirty: null, changes: [] }) });
  const record = readWritten(noGitOut);
  assert.deepEqual(record, { schema: 1, version: '2.1.0', gitCommit: null, gitDirty: null });
  const check = checkPackagedBuildInfo({ text: JSON.stringify(record), expectedVersion: '2.1.0', expectedCommit: null });
  assert.deepEqual(check.failures, []);
  assert.ok(check.notes.some((note) => note.includes('was not compared')));
});

for (const platform of ['linux', 'win32']) {
  test(`the afterPack hook writes build-info.json for ${platform} and signs nothing`, async (t) => {
    const appOutDir = tempDir(t);
    const logged = t.mock.method(console, 'log', () => {});
    await afterPack(fakeContext(appOutDir, { platform, extraMetadata: { gitCommit: SHA, gitDirty: false } }));
    assert.deepEqual(readWritten(appOutDir), { schema: 1, version: '2.1.0', gitCommit: SHA, gitDirty: false });
    assert.equal(logged.mock.callCount(), 1);
    assert.match(logged.mock.calls[0].arguments[0], /^\[after-pack\] wrote .*build-info\.json: version 2\.1\.0, gitCommit bbec712\w+, gitDirty false$/);
  });
}

test('checkPackagedBuildInfo explains every mismatch', () => {
  const expected = { expectedVersion: '2.1.0', expectedCommit: SHA, expectedDirty: false };
  const failuresFor = (text, overrides = {}) => checkPackagedBuildInfo({ text, ...expected, ...overrides }).failures.join('\n');
  const record = (fields) => JSON.stringify({ schema: 1, version: '2.1.0', gitCommit: SHA, gitDirty: false, ...fields });

  assert.equal(failuresFor(record({})), '');
  assert.match(failuresFor(null), /build-info\.json is missing/);
  assert.match(failuresFor('nope'), /is not valid JSON/);
  assert.match(failuresFor('"text"'), /is not a JSON object/);
  assert.match(failuresFor(record({ schema: '1' })), /has schema "1", expected 1/);
  assert.match(failuresFor(record({ version: '2.1.1' })), /records version "2\.1\.1", expected 2\.1\.0/);
  assert.match(failuresFor(record({ gitCommit: SHA.slice(0, 7) })), /records gitCommit "bbec712", expected HEAD/);
  assert.match(failuresFor(record({ gitDirty: true })), /records gitDirty true, expected false/);
  assert.equal(failuresFor(record({ gitDirty: true }), { expectedDirty: null }), '', 'null skips the dirty comparison');
  // Values the app would not report as written.
  assert.match(failuresFor(record({ gitCommit: SHA.toUpperCase() }), { expectedCommit: null }),
    /is not read back as written by the app: \{"gitCommit":null,"gitDirty":null\}/);
  assert.match(failuresFor(record({ gitDirty: 'yes' }), { expectedDirty: null }),
    /is not read back as written by the app: \{"gitCommit":"bbec7\w+","gitDirty":null\}/);
});
