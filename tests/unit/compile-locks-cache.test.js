'use strict';

// scripts/compile-python-locks.js: the uv cache that supplies the lock hashes
// must be private to this user, never a shared, guessable temp folder.

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');

const { prepareCacheDir, privateDirProblem } = require('../../scripts/compile-python-locks');

const POSIX = process.platform !== 'win32';

function scratch(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'lock-cache-test-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  return dir;
}

test('by default the cache is a new private folder inside the run\'s own temp folder', (t) => {
  const root = scratch(t);
  const dir = prepareCacheDir(root, {});
  assert.equal(dir, path.join(root, 'uv-cache'));
  assert.equal(privateDirProblem(dir), null);
  if (POSIX) {
    assert.equal(fs.statSync(dir).mode & 0o777, 0o700);
  }
  assert.throws(() => prepareCacheDir(root, {}), /EEXIST/, 'an existing folder is never adopted');
});

test('DEEPSEEK_OCR_LOCK_CACHE_DIR is created private, and reused only while it stays private', (t) => {
  const root = scratch(t);
  const wanted = path.join(root, 'kept', 'uv-cache');
  assert.equal(prepareCacheDir(root, { DEEPSEEK_OCR_LOCK_CACHE_DIR: wanted }), wanted);
  assert.equal(prepareCacheDir(root, { DEEPSEEK_OCR_LOCK_CACHE_DIR: wanted }), wanted);
  if (POSIX) {
    fs.chmodSync(wanted, 0o777);
    assert.throws(() => prepareCacheDir(root, { DEEPSEEK_OCR_LOCK_CACHE_DIR: wanted }), /writable by other users/);
    fs.chmodSync(wanted, 0o720);
    assert.throws(() => prepareCacheDir(root, { DEEPSEEK_OCR_LOCK_CACHE_DIR: wanted }), /writable by other users/);
  }
});

test('a link, a file or another user\'s folder is refused', { skip: !POSIX && 'POSIX owners and modes' }, (t) => {
  const root = scratch(t);
  const real = path.join(root, 'real');
  fs.mkdirSync(real, { mode: 0o700 });
  fs.symlinkSync(real, path.join(root, 'link'));
  fs.writeFileSync(path.join(root, 'file'), 'x');
  assert.match(privateDirProblem(path.join(root, 'link')), /not a real folder/);
  assert.match(privateDirProblem(path.join(root, 'file')), /not a real folder/);
  assert.match(privateDirProblem(real, { uid: process.getuid() + 1 }), /another user/);
  assert.equal(privateDirProblem(real), null);
  assert.throws(
    () => prepareCacheDir(root, { DEEPSEEK_OCR_LOCK_CACHE_DIR: path.join(root, 'link') }),
    /not a real folder/
  );
});

test('Windows skips the POSIX owner and mode checks', (t) => {
  const root = scratch(t);
  assert.equal(privateDirProblem(root, { platform: 'win32', uid: 12345 }), null);
});
