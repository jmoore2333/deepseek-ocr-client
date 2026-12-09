'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { afterEach, beforeEach, describe, it } = require('node:test');

const {
  MIGRATION_RECORD_FILE,
  getDataLayout,
  getMockModeIsolationError,
  isPathInside,
  migrateLegacyData,
  resolveDataRoot
} = require('../../lib/data-root');

const MODEL_SENTINEL = 'model-sentinel';
const OUTPUT_SENTINEL = '# queue result sentinel';
const QUEUE_RUN = 'queue_20260101_000000';
const JAN_2026 = new Date('2026-01-01T00:00:00Z');

function writeFile(filePath, content) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, content);
}

function readFile(filePath) {
  return fs.readFileSync(filePath, 'utf-8');
}

function exists(filePath) {
  return Boolean(fs.lstatSync(filePath, { throwIfNoEntry: false }));
}

function errorWithCode(code) {
  const error = new Error(`${code}: simulated failure`);
  error.code = code;
  return error;
}

function isCaseInsensitiveDir(dirPath) {
  const probe = path.join(dirPath, 'case-probe');
  fs.mkdirSync(probe);
  const insensitive = exists(path.join(dirPath, 'CASE-PROBE'));
  fs.rmdirSync(probe);
  return insensitive;
}

// Windows only allows symlinks with Developer Mode or elevation.
const SYMLINKS_SUPPORTED = (() => {
  const probeDir = fs.mkdtempSync(path.join(os.tmpdir(), 'deepseek-ocr-symlink-'));
  try {
    fs.writeFileSync(path.join(probeDir, 'target'), '');
    fs.symlinkSync('target', path.join(probeDir, 'link'));
    return true;
  } catch (error) {
    return false;
  } finally {
    fs.rmSync(probeDir, { recursive: true, force: true });
  }
})();

const SNAPSHOT_LINK = ['models--org--model', 'snapshots', 'rev1', 'model.safetensors'];

// The pre-2.1 layout: app data in <userData>/cache, Chromium's HTTP cache in
// <userData>/Cache/Cache_Data (the same folder on case-insensitive volumes).
// Hugging Face links snapshot files to blobs with relative symlinks.
function seedLegacyProfile(userDataPath) {
  const legacyCache = path.join(userDataPath, 'cache');
  writeFile(path.join(legacyCache, 'models', 'sentinel.bin'), MODEL_SENTINEL);
  writeFile(path.join(legacyCache, 'models', 'models--org--model', 'blobs', 'abc123'), 'weights');
  if (SYMLINKS_SUPPORTED) {
    const linkPath = path.join(legacyCache, 'models', ...SNAPSHOT_LINK);
    fs.mkdirSync(path.dirname(linkPath), { recursive: true });
    fs.symlinkSync(path.join('..', '..', 'blobs', 'abc123'), linkPath);
  }
  writeFile(path.join(legacyCache, 'outputs', QUEUE_RUN, 'result.md'), OUTPUT_SENTINEL);
  fs.utimesSync(path.join(legacyCache, 'outputs', QUEUE_RUN), JAN_2026, JAN_2026);
  writeFile(path.join(userDataPath, 'Cache', 'Cache_Data', 'f_000001'), 'cached page image');
  writeFile(path.join(userDataPath, 'python_env', '.setup-complete.json'), '{}');
  writeFile(path.join(userDataPath, 'python_env', 'uv-cache', 'wheel.whl'), 'wheel');
}

function stepFor(record, item) {
  return record.steps.find((step) => step.item === item);
}

function assertMigratedLayout(userDataPath, dataRoot) {
  const layout = getDataLayout(dataRoot);
  assert.equal(readFile(path.join(layout.modelCacheDir, 'sentinel.bin')), MODEL_SENTINEL);
  assert.equal(readFile(path.join(layout.outputsDir, QUEUE_RUN, 'result.md')), OUTPUT_SENTINEL);
  if (SYMLINKS_SUPPORTED) {
    assert.equal(readFile(path.join(layout.modelCacheDir, ...SNAPSHOT_LINK)), 'weights');
  }
  assert.equal(exists(path.join(userDataPath, 'cache')), false);
  assert.equal(exists(path.join(userDataPath, 'Cache')), false);
}

describe('resolveDataRoot', () => {
  it('uses <userData>/ocr-data on macOS', () => {
    const userDataPath = '/Users/me/Library/Application Support/deepseek-ocr-client';
    assert.equal(
      resolveDataRoot({ userDataPath, env: {}, platform: 'darwin', homeDir: '/Users/me' }),
      '/Users/me/Library/Application Support/deepseek-ocr-client/ocr-data'
    );
  });

  it('uses the non-roaming %LOCALAPPDATA% on Windows', () => {
    assert.equal(
      resolveDataRoot({
        userDataPath: 'C:\\Users\\me\\AppData\\Roaming\\deepseek-ocr-client',
        env: { LOCALAPPDATA: 'D:\\Local' },
        platform: 'win32',
        homeDir: 'C:\\Users\\me'
      }),
      'D:\\Local\\deepseek-ocr-client'
    );
  });

  it('falls back to <home>\\AppData\\Local on Windows without a usable LOCALAPPDATA', () => {
    for (const env of [{}, { LOCALAPPDATA: '' }, { LOCALAPPDATA: 'relative\\dir' }]) {
      assert.equal(
        resolveDataRoot({
          userDataPath: 'C:\\Users\\me\\AppData\\Roaming\\deepseek-ocr-client',
          env,
          platform: 'win32',
          homeDir: 'C:\\Users\\me'
        }),
        'C:\\Users\\me\\AppData\\Local\\deepseek-ocr-client'
      );
    }
  });

  it('uses $XDG_DATA_HOME on Linux and other Unix systems', () => {
    for (const platform of ['linux', 'freebsd']) {
      assert.equal(
        resolveDataRoot({
          userDataPath: '/home/me/.config/deepseek-ocr-client',
          env: { XDG_DATA_HOME: '/srv/xdg-data' },
          platform,
          homeDir: '/home/me'
        }),
        '/srv/xdg-data/deepseek-ocr-client'
      );
    }
  });

  it('falls back to ~/.local/share when XDG_DATA_HOME is unset, empty or relative', () => {
    for (const env of [{}, { XDG_DATA_HOME: '' }, { XDG_DATA_HOME: 'relative/data' }]) {
      assert.equal(
        resolveDataRoot({
          userDataPath: '/home/me/.config/deepseek-ocr-client',
          env,
          platform: 'linux',
          homeDir: '/home/me'
        }),
        '/home/me/.local/share/deepseek-ocr-client'
      );
    }
  });

  it('prefers DEEPSEEK_OCR_DATA_DIR on every platform', () => {
    assert.equal(
      resolveDataRoot({ userDataPath: '/u', env: { DEEPSEEK_OCR_DATA_DIR: '/mnt/ocr' }, platform: 'darwin', homeDir: '/h' }),
      '/mnt/ocr'
    );
    assert.equal(
      resolveDataRoot({ userDataPath: '/u', env: { DEEPSEEK_OCR_DATA_DIR: ' /mnt/ocr/ ' }, platform: 'linux', homeDir: '/h' }),
      '/mnt/ocr'
    );
    assert.equal(
      resolveDataRoot({
        userDataPath: 'C:\\u',
        env: { DEEPSEEK_OCR_DATA_DIR: 'E:\\OCR Data', LOCALAPPDATA: 'C:\\Local' },
        platform: 'win32',
        homeDir: 'C:\\h'
      }),
      'E:\\OCR Data'
    );
  });

  it('resolves a relative DEEPSEEK_OCR_DATA_DIR against the working directory', () => {
    assert.equal(
      resolveDataRoot({ userDataPath: '/u', env: { DEEPSEEK_OCR_DATA_DIR: 'ocr-data' }, platform: 'linux', homeDir: '/h' }),
      path.posix.resolve('ocr-data')
    );
  });

  it('ignores a blank DEEPSEEK_OCR_DATA_DIR', () => {
    assert.equal(
      resolveDataRoot({ userDataPath: '/u', env: { DEEPSEEK_OCR_DATA_DIR: '   ' }, platform: 'darwin', homeDir: '/h' }),
      '/u/ocr-data'
    );
  });
});

describe('isPathInside', () => {
  it('treats the parent itself and its descendants as inside', () => {
    assert.equal(isPathInside('/a/b', '/a/b', 'linux'), true);
    assert.equal(isPathInside('/a/b/c/d', '/a/b', 'linux'), true);
  });

  it('rejects siblings that share a name prefix and parents', () => {
    assert.equal(isPathInside('/a/bc', '/a/b', 'linux'), false);
    assert.equal(isPathInside('/a', '/a/b', 'linux'), false);
    assert.equal(isPathInside('/a/b/../c', '/a/b', 'linux'), false);
  });

  it('ignores case on Windows and macOS only', () => {
    assert.equal(isPathInside('C:\\Users\\ME\\Data', 'c:\\users\\me', 'win32'), true);
    assert.equal(isPathInside('/Users/Me/Profile/ocr-data', '/users/me/profile', 'darwin'), true);
    assert.equal(isPathInside('/Home/me/data', '/home/me', 'linux'), false);
  });
});

describe('getMockModeIsolationError', () => {
  const darwinProfile = '/tmp/e2e/user-data';

  it('allows normal (non-mock) runs without any switch', () => {
    assert.equal(
      getMockModeIsolationError({
        env: {},
        hasUserDataDirSwitch: false,
        userDataPath: darwinProfile,
        dataRoot: '/tmp/e2e/user-data/ocr-data',
        platform: 'darwin'
      }),
      null
    );
  });

  it('refuses a mock run without --user-data-dir', () => {
    const message = getMockModeIsolationError({
      env: { DEEPSEEK_MOCK_BACKEND: '1' },
      hasUserDataDirSwitch: false,
      userDataPath: darwinProfile,
      dataRoot: '/tmp/e2e/user-data/ocr-data',
      platform: 'darwin'
    });
    assert.match(message, /--user-data-dir/);
  });

  it('accepts a mock run whose default data root lives inside the isolated profile', () => {
    assert.equal(
      getMockModeIsolationError({
        env: { DEEPSEEK_MOCK_BACKEND: '1' },
        hasUserDataDirSwitch: true,
        userDataPath: darwinProfile,
        dataRoot: '/tmp/e2e/user-data/ocr-data',
        platform: 'darwin'
      }),
      null
    );
  });

  it('refuses a mock run whose default data root is outside the profile', () => {
    const message = getMockModeIsolationError({
      env: { DEEPSEEK_MOCK_BACKEND: '1' },
      hasUserDataDirSwitch: true,
      userDataPath: '/tmp/e2e/user-data',
      dataRoot: '/home/me/.local/share/deepseek-ocr-client',
      platform: 'linux'
    });
    assert.match(message, /DEEPSEEK_OCR_DATA_DIR/);
  });

  it('accepts a mock run with an explicit DEEPSEEK_OCR_DATA_DIR', () => {
    assert.equal(
      getMockModeIsolationError({
        env: { DEEPSEEK_MOCK_BACKEND: '1', DEEPSEEK_OCR_DATA_DIR: '/tmp/e2e/data' },
        hasUserDataDirSwitch: true,
        userDataPath: '/tmp/e2e/user-data',
        dataRoot: '/tmp/e2e/data',
        platform: 'linux'
      }),
      null
    );
  });
});

describe('migrateLegacyData', () => {
  let tempRoot;
  let userDataPath;
  let dataRoot;
  let logLines;

  const log = (level, message) => logLines.push(`${level}: ${message}`);

  // Simulates a data root on another volume: renames out of userData fail with EXDEV.
  const crossVolumeRename = (fromPath, toPath) => {
    if (isPathInside(fromPath, userDataPath) && !isPathInside(toPath, userDataPath)) {
      throw errorWithCode('EXDEV');
    }
    fs.renameSync(fromPath, toPath);
  };

  beforeEach(() => {
    tempRoot = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'deepseek-ocr-unit-')));
    userDataPath = path.join(tempRoot, 'user-data');
    dataRoot = path.join(tempRoot, 'data');
    fs.mkdirSync(userDataPath);
    logLines = [];
  });

  afterEach(() => {
    fs.rmSync(tempRoot, { recursive: true, force: true });
  });

  it('moves models, outputs and python_env with same-volume renames', () => {
    seedLegacyProfile(userDataPath);
    const modelInode = fs.statSync(path.join(userDataPath, 'cache', 'models', 'sentinel.bin')).ino;

    const record = migrateLegacyData({ userDataPath, dataRoot, log, now: () => JAN_2026 });

    assertMigratedLayout(userDataPath, dataRoot);
    const layout = getDataLayout(dataRoot);
    assert.equal(fs.statSync(path.join(layout.modelCacheDir, 'sentinel.bin')).ino, modelInode, 'renamed, not copied');
    assert.equal(readFile(path.join(layout.pythonEnvRoot, 'uv-cache', 'wheel.whl')), 'wheel');
    assert.equal(exists(path.join(userDataPath, 'python_env')), false);
    assert.equal(
      exists(path.join(layout.pythonEnvRoot, '.setup-complete.json')),
      false,
      'a moved virtual environment must be rebuilt'
    );

    assert.equal(stepFor(record, 'data-root').action, 'created');
    if (process.platform !== 'win32') {
      assert.equal(fs.statSync(dataRoot).mode & 0o777, 0o700, 'the data root is owner-only');
    }
    assert.equal(stepFor(record, 'models').action, 'moved');
    assert.equal(stepFor(record, 'outputs').action, 'moved');
    assert.equal(stepFor(record, 'python_env').action, 'moved');
    assert.equal(stepFor(record, 'legacy-chromium-cache').action, 'removed');
    assert.ok(record.steps.filter((step) => step.item === 'legacy-cache-dir').every((step) => step.action === 'removed'));

    const written = JSON.parse(readFile(path.join(userDataPath, MIGRATION_RECORD_FILE)));
    assert.equal(written.schema, 1);
    assert.equal(written.from, userDataPath);
    assert.equal(written.to, dataRoot);
    assert.equal(written.at, JAN_2026.toISOString());
    assert.deepEqual(written.steps, record.steps);
    assert.ok(logLines.every((line) => line.startsWith('info: ')), logLines.join('\n'));
  });

  it('is idempotent: a second run changes nothing and keeps the first record', () => {
    seedLegacyProfile(userDataPath);
    migrateLegacyData({ userDataPath, dataRoot, log, now: () => JAN_2026 });
    const recordPath = path.join(userDataPath, MIGRATION_RECORD_FILE);
    const firstRecord = readFile(recordPath);

    const second = migrateLegacyData({ userDataPath, dataRoot, log, now: () => new Date('2026-02-01T00:00:00Z') });

    assertMigratedLayout(userDataPath, dataRoot);
    assert.deepEqual(
      second.steps.map((step) => [step.item, step.action]),
      [
        ['data-root', 'exists'],
        ['models', 'absent'],
        ['outputs', 'absent'],
        ['python_env', 'absent'],
        ['legacy-chromium-cache', 'absent']
      ]
    );
    assert.equal(readFile(recordPath), firstRecord);
  });

  it('writes a record on a fresh profile, once', () => {
    const first = migrateLegacyData({ userDataPath, dataRoot, log, now: () => JAN_2026 });
    assert.equal(stepFor(first, 'data-root').action, 'created');
    const recordPath = path.join(userDataPath, MIGRATION_RECORD_FILE);
    const firstRecord = readFile(recordPath);

    migrateLegacyData({ userDataPath, dataRoot, log, now: () => new Date('2026-03-01T00:00:00Z') });
    assert.equal(readFile(recordPath), firstRecord);
  });

  it('handles cache and Cache being one folder on a case-insensitive volume', (t) => {
    if (!isCaseInsensitiveDir(tempRoot)) {
      t.skip('the temporary directory is on a case-sensitive file system');
      return;
    }
    seedLegacyProfile(userDataPath);
    // Precondition: Chromium's Cache_Data sits next to the app data in one folder.
    assert.deepEqual(fs.readdirSync(userDataPath).filter((name) => name.toLowerCase() === 'cache'), ['cache']);
    assert.deepEqual(fs.readdirSync(path.join(userDataPath, 'cache')).sort(), ['Cache_Data', 'models', 'outputs']);

    const record = migrateLegacyData({ userDataPath, dataRoot, log, now: () => JAN_2026 });

    assertMigratedLayout(userDataPath, dataRoot);
    assert.equal(record.steps.filter((step) => step.item === 'legacy-cache-dir').length, 1);
  });

  it('never deletes the shared legacy folder while it still holds data that could not be moved', () => {
    seedLegacyProfile(userDataPath);
    const failModelsRename = (fromPath, toPath) => {
      if (path.basename(fromPath) === 'models') {
        throw errorWithCode('EACCES');
      }
      fs.renameSync(fromPath, toPath);
    };

    const record = migrateLegacyData({
      userDataPath,
      dataRoot,
      log,
      platform: 'darwin',
      fsOps: { renameSync: failModelsRename }
    });

    assert.equal(stepFor(record, 'models').action, 'failed');
    assert.match(stepFor(record, 'models').error, /EACCES/);
    assert.equal(readFile(path.join(userDataPath, 'cache', 'models', 'sentinel.bin')), MODEL_SENTINEL);
    assert.equal(exists(path.join(dataRoot, 'models')), false);
    assert.equal(stepFor(record, 'outputs').action, 'moved');
    assert.equal(exists(path.join(userDataPath, 'Cache', 'Cache_Data')), false);
    const legacyDirSteps = record.steps.filter((step) => step.item === 'legacy-cache-dir');
    assert.ok(legacyDirSteps.some((step) => step.action === 'kept'));
    assert.ok(logLines.some((line) => line.startsWith('warn: models: failed')), logLines.join('\n'));

    // The next launch finishes the job.
    const retry = migrateLegacyData({ userDataPath, dataRoot, log });
    assert.equal(stepFor(retry, 'models').action, 'moved');
    assertMigratedLayout(userDataPath, dataRoot);
  });

  it('copies across volumes, keeping relative symlinks and timestamps, then removes the source', () => {
    seedLegacyProfile(userDataPath);

    const record = migrateLegacyData({ userDataPath, dataRoot, log, fsOps: { renameSync: crossVolumeRename } });

    assert.equal(stepFor(record, 'models').action, 'copied');
    assert.equal(stepFor(record, 'outputs').action, 'copied');
    const layout = getDataLayout(dataRoot);
    assert.equal(readFile(path.join(layout.modelCacheDir, 'sentinel.bin')), MODEL_SENTINEL);
    assert.equal(readFile(path.join(layout.outputsDir, QUEUE_RUN, 'result.md')), OUTPUT_SENTINEL);
    if (SYMLINKS_SUPPORTED) {
      const linkPath = path.join(layout.modelCacheDir, ...SNAPSHOT_LINK);
      assert.equal(fs.readlinkSync(linkPath), path.join('..', '..', 'blobs', 'abc123'));
      assert.equal(readFile(linkPath), 'weights');
    }
    assert.equal(fs.statSync(path.join(layout.outputsDir, QUEUE_RUN)).mtimeMs, JAN_2026.getTime());
    assert.equal(exists(path.join(userDataPath, 'cache', 'models')), false);
    assert.equal(exists(path.join(userDataPath, 'cache', 'outputs')), false);
    assert.equal(exists(`${layout.modelCacheDir}.migrating`), false);
    assert.equal(exists(`${layout.outputsDir}.migrating`), false);

    // python_env is never copied: it stays and setup rebuilds it at the data root.
    assert.equal(stepFor(record, 'python_env').action, 'kept');
    assert.equal(readFile(path.join(userDataPath, 'python_env', '.setup-complete.json')), '{}');
    assert.equal(exists(layout.pythonEnvRoot), false);
  });

  it('keeps the source intact when a cross-volume copy fails, and retries on the next run', () => {
    seedLegacyProfile(userDataPath);
    const diskFullCopy = (fromPath, toPath, mode) => {
      if (path.basename(fromPath) === 'abc123') {
        throw errorWithCode('ENOSPC');
      }
      fs.copyFileSync(fromPath, toPath, mode);
    };

    const record = migrateLegacyData({
      userDataPath,
      dataRoot,
      log,
      fsOps: { renameSync: crossVolumeRename, copyFileSync: diskFullCopy }
    });

    const layout = getDataLayout(dataRoot);
    assert.equal(stepFor(record, 'models').action, 'failed');
    assert.match(stepFor(record, 'models').error, /ENOSPC/);
    assert.equal(readFile(path.join(userDataPath, 'cache', 'models', 'sentinel.bin')), MODEL_SENTINEL);
    assert.equal(readFile(path.join(userDataPath, 'cache', 'models', 'models--org--model', 'blobs', 'abc123')), 'weights');
    assert.equal(exists(layout.modelCacheDir), false);
    assert.equal(exists(`${layout.modelCacheDir}.migrating`), false);

    const retry = migrateLegacyData({ userDataPath, dataRoot, log, fsOps: { renameSync: crossVolumeRename } });
    assert.equal(stepFor(retry, 'models').action, 'copied');
    assert.equal(readFile(path.join(layout.modelCacheDir, 'sentinel.bin')), MODEL_SENTINEL);
    assert.equal(exists(path.join(userDataPath, 'cache')), false);
  });

  it('merges into an existing target without overwriting anything', () => {
    const legacyOutputs = path.join(userDataPath, 'cache', 'outputs');
    const layout = getDataLayout(dataRoot);
    writeFile(path.join(legacyOutputs, 'queue_A', 'result.md'), 'legacy A');
    writeFile(path.join(legacyOutputs, 'queue_B', 'result.md'), 'legacy B');
    writeFile(path.join(layout.outputsDir, 'queue_A', 'result.md'), 'current A');

    const record = migrateLegacyData({ userDataPath, dataRoot, log });

    const step = stepFor(record, 'outputs');
    assert.equal(step.action, 'merged');
    assert.deepEqual(step.moved, ['queue_B']);
    assert.deepEqual(step.conflicts, ['queue_A']);
    assert.equal(readFile(path.join(layout.outputsDir, 'queue_A', 'result.md')), 'current A');
    assert.equal(readFile(path.join(layout.outputsDir, 'queue_B', 'result.md')), 'legacy B');
    assert.equal(readFile(path.join(legacyOutputs, 'queue_A', 'result.md')), 'legacy A');
    assert.equal(stepFor(record, 'legacy-cache-dir').action, 'kept');
  });

  it('leaves a legacy python_env alone when the data root already has one', () => {
    const layout = getDataLayout(dataRoot);
    writeFile(path.join(userDataPath, 'python_env', '.setup-complete.json'), 'legacy');
    writeFile(path.join(layout.pythonEnvRoot, '.setup-complete.json'), 'current');

    const record = migrateLegacyData({ userDataPath, dataRoot, log });

    assert.equal(stepFor(record, 'python_env').action, 'kept');
    assert.equal(readFile(path.join(userDataPath, 'python_env', '.setup-complete.json')), 'legacy');
    assert.equal(readFile(path.join(layout.pythonEnvRoot, '.setup-complete.json')), 'current');
  });

  it('keeps data that already lives at the data root (DEEPSEEK_OCR_DATA_DIR = legacy folder)', () => {
    seedLegacyProfile(userDataPath);
    const legacyRoot = path.join(userDataPath, 'cache');

    const record = migrateLegacyData({ userDataPath, dataRoot: legacyRoot, log });

    assert.equal(stepFor(record, 'models').action, 'kept');
    assert.equal(stepFor(record, 'outputs').action, 'kept');
    assert.equal(readFile(path.join(legacyRoot, 'models', 'sentinel.bin')), MODEL_SENTINEL);
    assert.equal(readFile(path.join(legacyRoot, 'outputs', QUEUE_RUN, 'result.md')), OUTPUT_SENTINEL);
  });

  it('does not delete Cache_Data when the data root is inside it', () => {
    writeFile(path.join(userDataPath, 'Cache', 'Cache_Data', 'f_000001'), 'cached');
    const nestedRoot = path.join(userDataPath, 'Cache', 'Cache_Data', 'data');

    const record = migrateLegacyData({ userDataPath, dataRoot: nestedRoot, log });

    assert.equal(stepFor(record, 'legacy-chromium-cache').action, 'kept');
    assert.equal(readFile(path.join(userDataPath, 'Cache', 'Cache_Data', 'f_000001')), 'cached');
  });

  it('retries transient rename failures on Windows only', () => {
    writeFile(path.join(userDataPath, 'cache', 'models', 'sentinel.bin'), MODEL_SENTINEL);
    let busyFailures = 0;
    const busyTwiceRename = (fromPath, toPath) => {
      if (path.basename(fromPath) === 'models' && busyFailures < 2) {
        busyFailures += 1;
        throw errorWithCode('EBUSY');
      }
      fs.renameSync(fromPath, toPath);
    };

    const onMac = migrateLegacyData({
      userDataPath,
      dataRoot,
      log,
      platform: 'darwin',
      fsOps: { renameSync: busyTwiceRename }
    });
    assert.equal(stepFor(onMac, 'models').action, 'failed');

    busyFailures = 0;
    const onWindows = migrateLegacyData({
      userDataPath,
      dataRoot,
      log,
      platform: 'win32',
      fsOps: { renameSync: busyTwiceRename }
    });
    assert.equal(stepFor(onWindows, 'models').action, 'moved');
    assert.equal(busyFailures, 2);
    assert.equal(readFile(path.join(dataRoot, 'models', 'sentinel.bin')), MODEL_SENTINEL);
  });

  it('bounds the total retry wait when renames keep failing on Windows', () => {
    const legacyOutputs = path.join(userDataPath, 'cache', 'outputs');
    const runNames = ['queue_1', 'queue_2', 'queue_3', 'queue_4', 'queue_5'];
    for (const name of runNames) {
      writeFile(path.join(legacyOutputs, name, 'result.md'), name);
    }
    fs.mkdirSync(getDataLayout(dataRoot).outputsDir, { recursive: true });
    const lockedRename = () => {
      throw errorWithCode('EPERM');
    };

    const started = Date.now();
    const record = migrateLegacyData({
      userDataPath,
      dataRoot,
      log,
      platform: 'win32',
      fsOps: { renameSync: lockedRename }
    });
    const elapsedMs = Date.now() - started;

    const step = stepFor(record, 'outputs');
    assert.equal(step.action, 'kept');
    assert.equal(step.errors.length, runNames.length);
    assert.ok(elapsedMs < 4500, `startup blocked for ${elapsedMs} ms`);
    for (const name of runNames) {
      assert.equal(readFile(path.join(legacyOutputs, name, 'result.md')), name);
    }
  });
});
