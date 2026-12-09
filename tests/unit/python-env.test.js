'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');
const { spawn } = require('node:child_process');

const {
  SETUP_LOCK_STALE_MS,
  acquireSetupLock,
  buildVenvWithSwap,
  findStandalonePython,
  readInstalledVersions,
  readVenvHome,
  reapOrphanedSetupChildren,
  recoverInterruptedSwap,
  removeLegacyPythonEnv,
  removeStalePythonInstalls
} = require('../../lib/python-env');

function tempDir(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'python-env-test-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  return dir;
}

function write(filePath, content = '') {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, content);
}

function makeFakeVenv(dir, marker) {
  write(path.join(dir, 'bin', 'python'), marker);
  write(path.join(dir, 'pyvenv.cfg'), `home = ${dir}\n`);
}

test('findStandalonePython picks the exact pinned patch, never another patch or the minor link', (t) => {
  const root = tempDir(t);
  write(path.join(root, 'cpython-3.11.11-macos-aarch64-none', 'bin', 'python3'));
  write(path.join(root, 'cpython-3.11.18-macos-aarch64-none', 'bin', 'python3'));
  write(path.join(root, 'cpython-3.11.20-macos-aarch64-none', 'bin', 'python3'));
  fs.symlinkSync(path.join(root, 'cpython-3.11.20-macos-aarch64-none'), path.join(root, 'cpython-3.11-macos-aarch64-none'));
  assert.equal(
    findStandalonePython(root, '3.11.18', { platform: 'darwin' }),
    path.join(root, 'cpython-3.11.18-macos-aarch64-none', 'bin', 'python3')
  );
  // 3.11.1 must not match 3.11.18's directory.
  assert.throws(() => findStandalonePython(root, '3.11.1', { platform: 'darwin' }), /Python 3\.11\.1 is not installed/);
});

test('findStandalonePython finds python.exe on Windows and reports a missing install dir', (t) => {
  const root = tempDir(t);
  write(path.join(root, 'cpython-3.11.18-windows-x86_64-none', 'python.exe'));
  assert.equal(
    findStandalonePython(root, '3.11.18', { platform: 'win32' }),
    path.join(root, 'cpython-3.11.18-windows-x86_64-none', 'python.exe')
  );
  assert.throws(() => findStandalonePython(path.join(root, 'missing'), '3.11.18'), /Python install directory not found/);
});

test('buildVenvWithSwap swaps in the new venv only after it verified', async (t) => {
  const root = tempDir(t);
  const venv = path.join(root, 'venv');
  makeFakeVenv(venv, 'old');
  const report = await buildVenvWithSwap({
    venvDir: venv,
    build: async (staging) => makeFakeVenv(staging, 'new'),
    verify: async (staging) => ({ verified: fs.readFileSync(path.join(staging, 'bin', 'python'), 'utf-8') })
  });
  assert.deepEqual(report, { verified: 'new' });
  assert.equal(fs.readFileSync(path.join(venv, 'bin', 'python'), 'utf-8'), 'new');
  assert.deepEqual(fs.readdirSync(root), ['venv']);
});

test('buildVenvWithSwap keeps the old venv when the build or the verification fails', async (t) => {
  const root = tempDir(t);
  const venv = path.join(root, 'venv');
  makeFakeVenv(venv, 'old');
  await assert.rejects(buildVenvWithSwap({
    venvDir: venv,
    build: async (staging) => { makeFakeVenv(staging, 'half'); throw new Error('download failed'); },
    verify: async () => ({})
  }), /download failed/);
  assert.equal(fs.readFileSync(path.join(venv, 'bin', 'python'), 'utf-8'), 'old');
  await assert.rejects(buildVenvWithSwap({
    venvDir: venv,
    build: async (staging) => makeFakeVenv(staging, 'new'),
    verify: async () => { throw new Error('import torch failed'); }
  }), /import torch failed/);
  assert.equal(fs.readFileSync(path.join(venv, 'bin', 'python'), 'utf-8'), 'old');
  assert.deepEqual(fs.readdirSync(root), ['venv'], 'venv.new is cleaned up');
});

test('buildVenvWithSwap works without a previous venv and replaces a stale venv.new', async (t) => {
  const root = tempDir(t);
  const venv = path.join(root, 'venv');
  write(path.join(root, 'venv.new', 'leftover'), 'x');
  await buildVenvWithSwap({
    venvDir: venv,
    build: async (staging) => {
      assert.equal(fs.existsSync(path.join(staging, 'leftover')), false);
      makeFakeVenv(staging, 'first');
    },
    verify: async () => ({})
  });
  assert.equal(fs.readFileSync(path.join(venv, 'bin', 'python'), 'utf-8'), 'first');
});

test('recoverInterruptedSwap restores venv.old when venv is missing, else removes it', (t) => {
  const root = tempDir(t);
  const venv = path.join(root, 'venv');
  assert.equal(recoverInterruptedSwap(venv), 'none');
  makeFakeVenv(`${venv}.old`, 'old');
  assert.equal(recoverInterruptedSwap(venv), 'restored');
  assert.equal(fs.readFileSync(path.join(venv, 'bin', 'python'), 'utf-8'), 'old');
  makeFakeVenv(`${venv}.old`, 'older');
  assert.equal(recoverInterruptedSwap(venv), 'removed-backup');
  assert.equal(fs.existsSync(`${venv}.old`), false);
  assert.equal(fs.readFileSync(path.join(venv, 'bin', 'python'), 'utf-8'), 'old');
});

test('removeStalePythonInstalls keeps the pinned version and whatever the venv points at', (t) => {
  const root = tempDir(t);
  const pythonDir = path.join(root, 'python');
  for (const name of ['cpython-3.11.11-macos-aarch64-none', 'cpython-3.11.18-macos-aarch64-none', 'cpython-3.10.16-macos-aarch64-none']) {
    write(path.join(pythonDir, name, 'bin', 'python3'));
  }
  fs.symlinkSync(path.join(pythonDir, 'cpython-3.11.18-macos-aarch64-none'), path.join(pythonDir, 'cpython-3.11-macos-aarch64-none'));
  write(path.join(pythonDir, '.lock'));
  const venv = path.join(root, 'venv');
  write(path.join(venv, 'pyvenv.cfg'), `home = ${path.join(pythonDir, 'cpython-3.10.16-macos-aarch64-none', 'bin')}\nversion_info = 3.10.16\n`);
  assert.equal(readVenvHome(venv), path.join(pythonDir, 'cpython-3.10.16-macos-aarch64-none', 'bin'));
  const removed = removeStalePythonInstalls({ pythonInstallDir: pythonDir, keepVersion: '3.11.18', venvDir: venv });
  assert.deepEqual(removed, ['cpython-3.11.11-macos-aarch64-none']);
  assert.deepEqual(fs.readdirSync(pythonDir).sort(), [
    '.lock', 'cpython-3.10.16-macos-aarch64-none', 'cpython-3.11-macos-aarch64-none', 'cpython-3.11.18-macos-aarch64-none'
  ]);
});

test('removeLegacyPythonEnv removes only a separate folder of known runtime entries', (t) => {
  const root = tempDir(t);
  const dataRoot = path.join(root, 'data');
  const pythonEnvRoot = path.join(dataRoot, 'python_env');
  fs.mkdirSync(pythonEnvRoot, { recursive: true });
  const legacy = path.join(root, 'userData', 'python_env');
  write(path.join(legacy, 'venv', 'bin', 'python'));
  write(path.join(legacy, 'python', 'cpython-3.11.11-macos-aarch64-none', 'bin', 'python3'));
  write(path.join(legacy, '.setup-complete.json'), '{}');
  assert.deepEqual(removeLegacyPythonEnv({ legacyRoot: legacy, pythonEnvRoot, dataRoot }), { action: 'removed' });
  assert.equal(fs.existsSync(legacy), false);
  assert.deepEqual(removeLegacyPythonEnv({ legacyRoot: legacy, pythonEnvRoot, dataRoot }), { action: 'absent' });
});

test('removeLegacyPythonEnv never touches the data root or unknown content', (t) => {
  const root = tempDir(t);
  const dataRoot = path.join(root, 'data');
  const pythonEnvRoot = path.join(dataRoot, 'python_env');
  write(path.join(pythonEnvRoot, 'venv', 'bin', 'python'));
  // Data root customized to the old userData location: the legacy path is the live runtime.
  assert.equal(removeLegacyPythonEnv({ legacyRoot: pythonEnvRoot, pythonEnvRoot, dataRoot }).action, 'kept');
  // Legacy folder that contains the data root.
  const outer = path.join(root, 'outer');
  write(path.join(outer, 'venv', 'x'));
  assert.equal(removeLegacyPythonEnv({ legacyRoot: outer, pythonEnvRoot: path.join(outer, 'data', 'python_env'), dataRoot: path.join(outer, 'data') }).action, 'kept');
  // Unknown entries (user files) keep it.
  const legacy = path.join(root, 'userData', 'python_env');
  write(path.join(legacy, 'venv', 'bin', 'python'));
  write(path.join(legacy, 'my-notes.txt'), 'keep me');
  const kept = removeLegacyPythonEnv({ legacyRoot: legacy, pythonEnvRoot, dataRoot });
  assert.equal(kept.action, 'kept');
  assert.match(kept.reason, /my-notes\.txt/);
  assert.equal(fs.readFileSync(path.join(legacy, 'my-notes.txt'), 'utf-8'), 'keep me');
  // A symlink is not followed.
  const link = path.join(root, 'link-env');
  fs.symlinkSync(pythonEnvRoot, link);
  assert.equal(removeLegacyPythonEnv({ legacyRoot: link, pythonEnvRoot, dataRoot }).action, 'kept');
  assert.ok(fs.existsSync(path.join(pythonEnvRoot, 'venv', 'bin', 'python')));
});

test('acquireSetupLock is exclusive per live process and taken over from a dead or stale one', (t) => {
  const root = tempDir(t);
  const lockPath = path.join(root, '.setup.lock');
  const first = acquireSetupLock(root);
  first.refresh();
  // The same process may re-acquire (e.g. Retry after a failure that skipped release).
  const again = acquireSetupLock(root);
  // A different live process (our parent) holds a fresh lock: refused, and
  // releasing our old handle leaves the other holder's lock alone.
  fs.writeFileSync(lockPath, JSON.stringify({ pid: process.ppid }));
  assert.throws(() => acquireSetupLock(root), (error) => error.code === 'setup_locked' && /Wait for it to finish/.test(error.message));
  first.release();
  assert.equal(fs.existsSync(lockPath), true);
  // The same live pid, but not refreshed for longer than SETUP_LOCK_STALE_MS (a reused pid): taken over.
  const old = new Date(Date.now() - SETUP_LOCK_STALE_MS - 1000);
  fs.utimesSync(lockPath, old, old);
  const stale = acquireSetupLock(root);
  stale.release();
  assert.equal(fs.existsSync(lockPath), false);
  // A dead process holds it: taken over.
  fs.writeFileSync(lockPath, JSON.stringify({ pid: 2 ** 22 + 12345 }));
  const takeover = acquireSetupLock(root);
  takeover.release();
  assert.equal(fs.existsSync(lockPath), false);
  again.release();
});

function busyRename(failures, code = 'EBUSY') {
  const calls = [];
  const renameSync = (from, to) => {
    calls.push([path.basename(from), path.basename(to)]);
    if (failures(from, to, calls.length)) {
      throw Object.assign(new Error(`${code}: resource busy or locked, rename '${from}'`), { code });
    }
    fs.renameSync(from, to);
  };
  return { renameSync, calls };
}

async function buildNewVenv(venvDir, options) {
  return buildVenvWithSwap({
    venvDir,
    build: async (staging) => makeFakeVenv(staging, 'new'),
    verify: async () => ({ ok: true }),
    retryDelaysMs: [1, 1, 1],
    ...options
  });
}

test('buildVenvWithSwap retries a rename that Windows refuses for a moment', async (t) => {
  const venvDir = path.join(tempDir(t), 'venv');
  makeFakeVenv(venvDir, 'old');
  // An antivirus scan holds the old venv for the first two attempts.
  const { renameSync, calls } = busyRename((from, to, count) => to.endsWith('venv.old') && count <= 2);
  await buildNewVenv(venvDir, { platform: 'win32', renameSync });
  assert.equal(fs.readFileSync(path.join(venvDir, 'bin', 'python'), 'utf-8'), 'new');
  assert.deepEqual(calls.map(([, to]) => to), ['venv.old', 'venv.old', 'venv.old', 'venv']);
  assert.equal(fs.existsSync(`${venvDir}.old`), false);
});

test('buildVenvWithSwap reports a venv in use as venv_in_use and keeps the working venv', async (t) => {
  const venvDir = path.join(tempDir(t), 'venv');
  makeFakeVenv(venvDir, 'old');
  const windows = busyRename((from, to) => to.endsWith('venv.old'), 'EPERM');
  await assert.rejects(buildNewVenv(venvDir, { platform: 'win32', renameSync: windows.renameSync }), (error) => {
    assert.equal(error.code, 'venv_in_use');
    assert.equal(error.stage, 'setup');
    assert.match(error.message, /could not be replaced: EPERM/);
    assert.match(error.hint, /Close those programs, then choose Restart OCR engine\./);
    return true;
  });
  assert.equal(windows.calls.length, 4, 'first attempt plus three retries');
  assert.equal(fs.readFileSync(path.join(venvDir, 'bin', 'python'), 'utf-8'), 'old');
  assert.equal(fs.existsSync(`${venvDir}.new`), false, 'the verified copy does not stay behind');
  // Elsewhere there is nothing to wait for: no retry.
  const posix = busyRename((from, to) => to.endsWith('venv.old'));
  await assert.rejects(buildNewVenv(venvDir, { platform: 'linux', renameSync: posix.renameSync }), (error) => error.code === 'venv_in_use');
  assert.equal(posix.calls.length, 1);
});

test('buildVenvWithSwap puts the old venv back when the new one cannot be moved into place', async (t) => {
  const venvDir = path.join(tempDir(t), 'venv');
  makeFakeVenv(venvDir, 'old');
  const { renameSync } = busyRename((from, to) => from.endsWith('venv.new'));
  await assert.rejects(buildNewVenv(venvDir, { platform: 'linux', renameSync }), (error) => error.code === 'venv_in_use');
  assert.equal(fs.readFileSync(path.join(venvDir, 'bin', 'python'), 'utf-8'), 'old');
  assert.equal(fs.existsSync(`${venvDir}.new`), false);
  assert.equal(fs.existsSync(`${venvDir}.old`), false);
});

test('readInstalledVersions reads dist-info folders without running Python', (t) => {
  const venvDir = path.join(tempDir(t), 'venv');
  const site = path.join(venvDir, 'lib', 'python3.11', 'site-packages');
  for (const name of ['torch-2.6.0+cu124.dist-info', 'mlx_vlm-0.5.0.dist-info', 'PyYAML-6.0.2.dist-info', 'torch', 'README.txt']) {
    fs.mkdirSync(path.join(site, name), { recursive: true });
  }
  const versions = readInstalledVersions(venvDir, { platform: 'darwin' });
  assert.deepEqual([...versions].sort(), [['mlx-vlm', '0.5.0'], ['pyyaml', '6.0.2'], ['torch', '2.6.0+cu124']]);
  const windowsVenv = path.join(tempDir(t), 'venv');
  fs.mkdirSync(path.join(windowsVenv, 'Lib', 'site-packages', 'certifi-2026.11.20.dist-info'), { recursive: true });
  assert.equal(readInstalledVersions(windowsVenv, { platform: 'win32' }).get('certifi'), '2026.11.20');
  assert.equal(readInstalledVersions(path.join(tempDir(t), 'missing'), { platform: 'darwin' }), null);
});

test('acquireSetupLock records the running setup children in the lock file', (t) => {
  const root = tempDir(t);
  const lockPath = path.join(root, '.setup.lock');
  const lock = acquireSetupLock(root);
  lock.trackChild({ pid: 4242, command: '/app/runtime/uv' });
  lock.trackChild({ pid: 4343, command: '/data/python_env/venv/bin/python' });
  assert.deepEqual(JSON.parse(fs.readFileSync(lockPath, 'utf-8')).children.map((child) => child.pid), [4242, 4343]);
  lock.untrackChild(4242);
  const record = JSON.parse(fs.readFileSync(lockPath, 'utf-8'));
  assert.equal(record.pid, process.pid);
  assert.deepEqual(record.children, [{ pid: 4343, command: '/data/python_env/venv/bin/python' }]);
  lock.release();
  assert.equal(fs.existsSync(lockPath), false);
});

test('reapOrphanedSetupChildren stops only identified children of a dead holder', async (t) => {
  const root = tempDir(t);
  const pythonEnvRoot = path.join(root, 'python_env');
  fs.mkdirSync(pythonEnvRoot);
  const uv = '/Applications/DeepSeek OCR.app/Contents/Resources/runtime/uv';
  const writeLock = (holderPid, children) => fs.writeFileSync(path.join(pythonEnvRoot, '.setup.lock'), JSON.stringify({ pid: holderPid, children }));
  const commandLines = {
    101: `${uv} pip sync /app/locks/mlx.txt --python ${pythonEnvRoot}/venv.new/bin/python --require-hashes`,
    102: '/usr/bin/vim notes.txt', // the pid was reused by something else
    103: `${uv} cache prune --no-config` // no python_env path: not provably ours
  };
  const alive = new Set([101, 102, 103]);
  const killed = [];
  const options = {
    platform: 'darwin',
    isAlive: (pid) => alive.has(pid),
    readCommand: async (pid) => commandLines[pid] || null,
    kill: (pid) => { killed.push(pid); alive.delete(pid); },
    waitMs: 100
  };
  const children = [101, 102, 103].map((pid) => ({ pid, command: uv }));
  writeLock(999999, children);
  assert.deepEqual(await reapOrphanedSetupChildren(pythonEnvRoot, options), [101]);
  assert.deepEqual(killed, [101]);
  // A live, fresh holder still owns its children.
  alive.add(101);
  alive.add(999999);
  killed.length = 0;
  assert.deepEqual(await reapOrphanedSetupChildren(pythonEnvRoot, options), []);
  // Windows kills them with the app (job object); no lock, nothing to do.
  assert.deepEqual(await reapOrphanedSetupChildren(pythonEnvRoot, { ...options, platform: 'win32' }), []);
  fs.rmSync(path.join(pythonEnvRoot, '.setup.lock'));
  assert.deepEqual(await reapOrphanedSetupChildren(pythonEnvRoot, options), []);
  assert.deepEqual(killed, []);
});

test('a setup child that outlived a killed app is stopped before the next setup', { skip: process.platform === 'win32' }, async (t) => {
  const root = tempDir(t);
  const pythonEnvRoot = path.join(root, 'python_env');
  const libDir = path.resolve(__dirname, '..', '..', 'lib');
  const parentScript = path.join(root, 'parent.js');
  // Stands in for the app during setup: holds the lock and runs a long,
  // silent child (like a uv download) through the setup runner.
  fs.writeFileSync(parentScript, `
    const path = require('path');
    const { acquireSetupLock } = require(${JSON.stringify(path.join(libDir, 'python-env'))});
    const { createProcessRunner } = require(${JSON.stringify(path.join(libDir, 'setup-process'))});
    const pythonEnvRoot = process.argv[2];
    const lock = acquireSetupLock(pythonEnvRoot);
    createProcessRunner().run(process.execPath, ['-e', 'setTimeout(() => {}, 60000)', pythonEnvRoot], {
      onSpawn: (info) => { lock.trackChild(info); console.log('child ' + info.pid); }
    }).catch(() => {});
    setInterval(() => {}, 1000);
  `);
  const parent = spawn(process.execPath, [parentScript, pythonEnvRoot], { stdio: ['ignore', 'pipe', 'inherit'] });
  let childPid = null;
  t.after(() => {
    for (const pid of [parent.pid, childPid]) {
      try { process.kill(pid, 'SIGKILL'); } catch (error) { /* gone */ }
    }
  });
  childPid = await new Promise((resolve, reject) => {
    let text = '';
    parent.stdout.on('data', (chunk) => {
      text += chunk;
      const match = /child (\d+)/.exec(text);
      if (match) {
        resolve(Number(match[1]));
      }
    });
    parent.on('exit', () => reject(new Error('parent exited early')));
  });
  parent.removeAllListeners('exit');
  const parentExited = new Promise((resolve) => parent.once('exit', resolve));
  parent.kill('SIGKILL');
  await parentExited;
  const isAlive = (pid) => { try { process.kill(pid, 0); return true; } catch (error) { return error.code === 'EPERM'; } };
  assert.equal(isAlive(childPid), true, 'the detached child survives its parent');

  const stopped = await reapOrphanedSetupChildren(pythonEnvRoot, { platform: process.platform });
  assert.deepEqual(stopped, [childPid]);
  assert.equal(isAlive(childPid), false);
  // The dead holder's lock can then be taken over as before.
  acquireSetupLock(pythonEnvRoot).release();
});
