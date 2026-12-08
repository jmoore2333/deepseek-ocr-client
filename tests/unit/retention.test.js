'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { afterEach, beforeEach, describe, it } = require('node:test');

const {
  DEFAULT_RETENTION_POLICY,
  applyConfirmedCleanup,
  getDirectorySize,
  isRunId,
  isStartupCleanupConfirmed,
  listRuns,
  normalizeRetentionCriteria,
  normalizeRetentionPolicy,
  prepareRetentionPolicyUpdate,
  previewRetentionCleanup,
  readRetentionPolicy,
  runStartupCleanup,
  isSameOutputsDir
} = require('../../lib/retention');

const DAY_MS = 24 * 60 * 60 * 1000;
const NOW_MS = Date.parse('2026-06-01T12:00:00Z');
const LEGACY_POLICY = { outputRetentionDays: 30, maxQueueRuns: 40, downloadCacheRetentionDays: 30, cleanupOnStartup: true };

function exists(filePath) {
  return Boolean(fs.lstatSync(filePath, { throwIfNoEntry: false }));
}

function confirmedPolicy(criteria, outputsDir = null) {
  const result = prepareRetentionPolicyUpdate(null, { ...criteria, cleanupOnStartup: true, confirmStartupCleanup: true }, {
    now: new Date('2026-05-01T00:00:00Z'),
    outputsDir
  });
  assert.equal(result.ok, true);
  return result.policy;
}

describe('normalizeRetentionPolicy / readRetentionPolicy', () => {
  it('defaults to keeping everything and no startup cleanup', () => {
    assert.deepEqual(DEFAULT_RETENTION_POLICY, {
      schemaVersion: 2,
      outputRetentionDays: 0,
      maxQueueRuns: 0,
      cleanupOnStartup: false,
      startupCleanupConfirmedAt: null,
      startupCleanupConfirmedFor: null
    });
    for (const input of [undefined, null, {}, [], 'policy', 42]) {
      assert.deepEqual(normalizeRetentionPolicy(input), DEFAULT_RETENTION_POLICY);
    }
  });

  it('accepts 0 (unlimited) for days and runs', () => {
    const policy = normalizeRetentionPolicy({ outputRetentionDays: 0, maxQueueRuns: 0 });
    assert.equal(policy.outputRetentionDays, 0);
    assert.equal(policy.maxQueueRuns, 0);
  });

  it('keeps the limits of a 2.0.x policy but never its unconfirmed startup cleanup', () => {
    const { policy, startupCleanupNeedsConfirmation } = readRetentionPolicy(LEGACY_POLICY);
    assert.deepEqual(policy, {
      schemaVersion: 2,
      outputRetentionDays: 30,
      maxQueueRuns: 40,
      cleanupOnStartup: false,
      startupCleanupConfirmedAt: null,
      startupCleanupConfirmedFor: null
    });
    assert.equal(startupCleanupNeedsConfirmation, true);
    // The obsolete download-cache setting is dropped.
    assert.equal('downloadCacheRetentionDays' in policy, false);
  });

  it('clamps out-of-range numbers and parses numeric strings', () => {
    assert.deepEqual(
      normalizeRetentionCriteria({ outputRetentionDays: -5, maxQueueRuns: 5000 }),
      { outputRetentionDays: 0, maxQueueRuns: 1000 }
    );
    assert.equal(normalizeRetentionCriteria({ outputRetentionDays: '12' }).outputRetentionDays, 12);
    assert.equal(normalizeRetentionCriteria({ outputRetentionDays: 99999 }).outputRetentionDays, 3650);
    assert.equal(normalizeRetentionCriteria({ outputRetentionDays: 7.9 }).outputRetentionDays, 7);
  });

  it('falls back for values that are not numbers or booleans', () => {
    assert.deepEqual(
      normalizeRetentionPolicy({ outputRetentionDays: 'soon', maxQueueRuns: null, cleanupOnStartup: 'true' }),
      DEFAULT_RETENTION_POLICY
    );
    assert.equal(readRetentionPolicy({ cleanupOnStartup: 'true' }).startupCleanupNeedsConfirmation, false);
  });
});

describe('startup cleanup confirmation', () => {
  it('is confirmed only for the limits it was confirmed for', () => {
    const policy = confirmedPolicy({ outputRetentionDays: 30, maxQueueRuns: 5 });
    assert.equal(policy.cleanupOnStartup, true);
    assert.equal(policy.startupCleanupConfirmedAt, '2026-05-01T00:00:00.000Z');
    assert.deepEqual(policy.startupCleanupConfirmedFor, { outputRetentionDays: 30, maxQueueRuns: 5 });
    assert.equal(isStartupCleanupConfirmed(policy), true);
    assert.equal(readRetentionPolicy(policy).policy.cleanupOnStartup, true);

    // Limits changed elsewhere (another tool editing the file): off until re-confirmed.
    const edited = { ...policy, outputRetentionDays: 1 };
    assert.equal(isStartupCleanupConfirmed(edited), false);
    assert.deepEqual(
      { cleanupOnStartup: readRetentionPolicy(edited).policy.cleanupOnStartup, needs: readRetentionPolicy(edited).startupCleanupNeedsConfirmation },
      { cleanupOnStartup: false, needs: true }
    );
  });

  it('is confirmed only for the results folder the dialog named', () => {
    const confirmedDir = path.join(path.sep, 'data', 'ocr', 'outputs');
    const policy = confirmedPolicy({ outputRetentionDays: 30, maxQueueRuns: 5 }, confirmedDir);
    assert.deepEqual(policy.startupCleanupConfirmedFor, { outputRetentionDays: 30, maxQueueRuns: 5, outputsDir: confirmedDir });
    assert.equal(isStartupCleanupConfirmed(policy, { outputsDir: confirmedDir }), true);
    assert.equal(isStartupCleanupConfirmed(policy, { outputsDir: path.join(confirmedDir, '..', 'outputs') }), true);
    // Another data folder (DEEPSEEK_OCR_DATA_DIR set for one launch, not for another).
    const otherDir = path.join(path.sep, 'archive', 'outputs');
    assert.equal(isStartupCleanupConfirmed(policy, { outputsDir: otherDir }), false);
    assert.deepEqual(
      { on: readRetentionPolicy(policy, { outputsDir: otherDir }).policy.cleanupOnStartup, needs: readRetentionPolicy(policy, { outputsDir: otherDir }).startupCleanupNeedsConfirmation },
      { on: false, needs: true }
    );
    // A confirmation that names no folder (an earlier 2.1 build) holds for none.
    const { outputsDir: _unused, ...withoutFolder } = policy.startupCleanupConfirmedFor;
    assert.equal(isStartupCleanupConfirmed({ ...policy, startupCleanupConfirmedFor: withoutFolder }, { outputsDir: confirmedDir }), false);
    // Names compare like the default disks do.
    assert.equal(isSameOutputsDir('/Users/me/OCR/outputs', '/users/me/ocr/outputs', 'darwin'), true);
    assert.equal(isSameOutputsDir('C:\\OCR\\outputs', 'c:\\ocr\\outputs\\', 'win32'), true);
    assert.equal(isSameOutputsDir('/home/me/OCR/outputs', '/home/me/ocr/outputs', 'linux'), false);
  });

  it('keeps the confirmed results folder when the same limits are saved again', () => {
    const confirmedDir = path.join(path.sep, 'data', 'ocr', 'outputs');
    const policy = confirmedPolicy({ outputRetentionDays: 30, maxQueueRuns: 5 }, confirmedDir);
    const again = prepareRetentionPolicyUpdate(policy, { outputRetentionDays: 30, maxQueueRuns: 5, cleanupOnStartup: true }, { outputsDir: confirmedDir });
    assert.equal(again.ok, true);
    assert.equal(again.policy.startupCleanupConfirmedFor.outputsDir, confirmedDir);
    // From another data folder, keeping it on needs a new confirmation.
    const elsewhere = prepareRetentionPolicyUpdate(policy, { outputRetentionDays: 30, maxQueueRuns: 5, cleanupOnStartup: true }, {
      outputsDir: path.join(path.sep, 'archive', 'outputs')
    });
    assert.equal(elsewhere.ok, false);
    assert.equal(elsewhere.errorCode, 'startup_cleanup_unconfirmed');
  });

  it('rejects confirmations without a schema version, a valid time or exact limits', () => {
    const policy = confirmedPolicy({ outputRetentionDays: 30, maxQueueRuns: 0 });
    assert.equal(isStartupCleanupConfirmed({ ...policy, schemaVersion: 1 }), false);
    assert.equal(isStartupCleanupConfirmed({ ...policy, schemaVersion: undefined }), false);
    assert.equal(isStartupCleanupConfirmed({ ...policy, startupCleanupConfirmedAt: 'yesterday' }), false);
    assert.equal(isStartupCleanupConfirmed({ ...policy, startupCleanupConfirmedAt: null }), false);
    assert.equal(isStartupCleanupConfirmed({ ...policy, startupCleanupConfirmedFor: { outputRetentionDays: 30 } }), false);
    assert.equal(isStartupCleanupConfirmed({ ...policy, startupCleanupConfirmedFor: { outputRetentionDays: '30', maxQueueRuns: 0 } }), false);
    assert.equal(isStartupCleanupConfirmed(LEGACY_POLICY), false);
  });

  it('refuses to turn startup cleanup on without a confirmation', () => {
    const result = prepareRetentionPolicyUpdate(LEGACY_POLICY, { outputRetentionDays: 30, maxQueueRuns: 40, cleanupOnStartup: true });
    assert.deepEqual(result, {
      ok: false,
      errorCode: 'startup_cleanup_unconfirmed',
      error: 'Startup cleanup must be confirmed for these limits before it can be turned on.'
    });
  });

  it('keeps an existing confirmation when the limits do not change, and asks again when they do', () => {
    const stored = confirmedPolicy({ outputRetentionDays: 30, maxQueueRuns: 0 });
    const same = prepareRetentionPolicyUpdate(stored, { outputRetentionDays: 30, maxQueueRuns: 0, cleanupOnStartup: true });
    assert.equal(same.ok, true);
    assert.equal(same.policy.startupCleanupConfirmedAt, stored.startupCleanupConfirmedAt);

    const stricter = prepareRetentionPolicyUpdate(stored, { outputRetentionDays: 7, maxQueueRuns: 0, cleanupOnStartup: true });
    assert.equal(stricter.ok, false);
    assert.equal(stricter.errorCode, 'startup_cleanup_unconfirmed');
  });

  it('turning startup cleanup off clears the confirmation and keeps the limits', () => {
    const stored = confirmedPolicy({ outputRetentionDays: 30, maxQueueRuns: 0 });
    const result = prepareRetentionPolicyUpdate(stored, { outputRetentionDays: 30, maxQueueRuns: 0, cleanupOnStartup: false });
    assert.deepEqual(result, {
      ok: true,
      policy: { ...DEFAULT_RETENTION_POLICY, outputRetentionDays: 30 }
    });
  });

  it('fills omitted limits from the stored policy', () => {
    const result = prepareRetentionPolicyUpdate(LEGACY_POLICY, {});
    assert.equal(result.ok, true);
    assert.equal(result.policy.outputRetentionDays, 30);
    assert.equal(result.policy.maxQueueRuns, 40);
    assert.equal(result.policy.cleanupOnStartup, false);
  });
});

describe('run folders', () => {
  let tempRoot;
  let outputsDir;

  function makeQueueRun(name, ageDays, sizeBytes = 10) {
    const runDir = path.join(outputsDir, name);
    fs.mkdirSync(path.join(runDir, 'images'), { recursive: true });
    fs.writeFileSync(path.join(runDir, 'result.md'), 'x'.repeat(sizeBytes));
    const mtime = new Date(NOW_MS - (ageDays * DAY_MS));
    fs.utimesSync(runDir, mtime, mtime);
    return runDir;
  }

  function preview(criteria) {
    return previewRetentionCleanup(outputsDir, criteria, { nowMs: NOW_MS });
  }

  function apply(criteria, runIds) {
    return applyConfirmedCleanup(outputsDir, criteria, runIds, { nowMs: NOW_MS });
  }

  beforeEach(() => {
    tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'deepseek-ocr-retention-'));
    outputsDir = path.join(tempRoot, 'outputs');
    fs.mkdirSync(outputsDir);
  });

  afterEach(() => {
    fs.rmSync(tempRoot, { recursive: true, force: true });
  });

  it('recognizes only bare queue_* and single_* folder names as run ids', () => {
    assert.equal(isRunId('queue_20260101_000000'), true);
    assert.equal(isRunId('single_20261208_120000_123'), true);
    for (const value of ['queue_', 'single_', 'queue', 'single', 'images', 'result.mmd', 'singles', '../queue_x',
      '../single_x', 'queue_x/..', 'single_x/y', 'queue_a\\b', 'single_\0', 42, null, 'q'.repeat(300)]) {
      assert.equal(isRunId(value), false, String(value));
    }
  });

  it('treats single runs like queue runs, newest first, and never touches loose 2.0 files', () => {
    makeQueueRun('queue_a', 30);
    makeQueueRun('single_b', 20);
    makeQueueRun('single_c', 1);
    fs.writeFileSync(path.join(outputsDir, 'result.mmd'), 'a 2.0 single result');
    fs.mkdirSync(path.join(outputsDir, 'images'));
    const old = new Date(NOW_MS - 200 * DAY_MS);
    fs.utimesSync(path.join(outputsDir, 'images'), old, old);

    assert.deepEqual(listRuns(outputsDir).map((run) => run.id), ['single_c', 'single_b', 'queue_a']);
    // The preview lists the oldest first.
    assert.deepEqual(preview({ maxQueueRuns: 1 }).runs.map((run) => run.id), ['queue_a', 'single_b']);
    const report = apply({ outputRetentionDays: 10 }, ['single_b', 'queue_a', 'images', 'result.mmd']);
    assert.deepEqual(report.removed.map((run) => run.id), ['single_b', 'queue_a']);
    assert.deepEqual(report.skipped.map((entry) => entry.reason), ['not-a-run', 'not-a-run']);
    assert.deepEqual(fs.readdirSync(outputsDir).sort(), ['images', 'result.mmd', 'single_c']);
  });

  it('previews nothing under the default (unlimited) policy', () => {
    makeQueueRun('queue_old', 400);
    const result = preview(DEFAULT_RETENTION_POLICY);
    assert.equal(result.unlimited, true);
    assert.deepEqual(result.runs, []);
    assert.equal(result.scannedRuns, 1);
    assert.equal(result.keptRuns, 1);
  });

  it('previews the exact runs, oldest first, with date, size and reasons, and deletes nothing', () => {
    makeQueueRun('queue_c', 1, 7);
    makeQueueRun('queue_a', 2, 7);
    makeQueueRun('queue_b', 40, 5);
    makeQueueRun('queue_d', 50, 3);

    const result = preview({ outputRetentionDays: 30, maxQueueRuns: 3 });

    assert.deepEqual(result.runs.map((run) => [run.id, run.sizeBytes, run.reasons]), [
      ['queue_d', 3, ['older-than-limit', 'beyond-run-limit']],
      ['queue_b', 5, ['older-than-limit']]
    ]);
    assert.equal(result.runs[0].modifiedAt, new Date(NOW_MS - 50 * DAY_MS).toISOString());
    assert.equal(result.totalBytes, 8);
    assert.equal(result.keptRuns, 2);
    assert.equal(result.outputsDir, outputsDir);
    assert.deepEqual(fs.readdirSync(outputsDir).sort(), ['queue_a', 'queue_b', 'queue_c', 'queue_d']);
  });

  it('deletes exactly the confirmed runs', () => {
    makeQueueRun('queue_new', 1);
    makeQueueRun('queue_old1', 40, 4);
    makeQueueRun('queue_old2', 41, 6);
    const criteria = { outputRetentionDays: 30 };

    const report = apply(criteria, ['queue_old2']);

    assert.deepEqual(report.removed, [{ id: 'queue_old2', sizeBytes: 6 }]);
    assert.equal(report.removedQueueRuns, 1);
    assert.equal(report.removedQueueBytes, 6);
    assert.deepEqual(fs.readdirSync(outputsDir).sort(), ['queue_new', 'queue_old1']);
  });

  it('deletes nothing without a confirmed list', () => {
    makeQueueRun('queue_old', 400);
    for (const runIds of [undefined, null, 'queue_old', {}, []]) {
      const report = apply({ outputRetentionDays: 1 }, runIds);
      assert.equal(report.removedQueueRuns, 0);
    }
    assert.ok(exists(path.join(outputsDir, 'queue_old')));
  });

  it('never deletes a run created after the preview, nor one that no longer matches', () => {
    makeQueueRun('queue_1', 3);
    makeQueueRun('queue_2', 2);
    const listed = preview({ maxQueueRuns: 1 }).runs.map((run) => run.id);
    assert.deepEqual(listed, ['queue_1']);

    // A new run pushes queue_2 beyond the limit too, but it was never confirmed.
    makeQueueRun('queue_3', 0);
    // A run the user listed but then touched no longer matches the age limit.
    const report = apply({ maxQueueRuns: 1 }, [...listed, 'queue_3']);

    assert.deepEqual(report.removed.map((run) => run.id), ['queue_1']);
    assert.deepEqual(report.skipped, [{ id: 'queue_3', reason: 'no-longer-matches' }]);
    assert.deepEqual(fs.readdirSync(outputsDir).sort(), ['queue_2', 'queue_3']);

    makeQueueRun('queue_touched', 10);
    const ageReport = apply({ outputRetentionDays: 30 }, ['queue_touched']);
    assert.deepEqual(ageReport.skipped, [{ id: 'queue_touched', reason: 'no-longer-matches' }]);
    assert.ok(exists(path.join(outputsDir, 'queue_touched')));
  });

  it('only touches real queue_* folders directly inside the outputs folder', () => {
    makeQueueRun('queue_old', 100);
    fs.mkdirSync(path.join(outputsDir, 'images'));
    fs.writeFileSync(path.join(outputsDir, 'result.mmd'), 'single result');
    fs.writeFileSync(path.join(outputsDir, 'queue_notes.txt'), 'a file, not a run');
    const outside = path.join(tempRoot, 'queue_outside');
    fs.mkdirSync(outside);
    fs.writeFileSync(path.join(outside, 'keep.md'), 'not inside outputs');
    const old = new Date(NOW_MS - 200 * DAY_MS);
    fs.utimesSync(outside, old, old);
    // A junction needs no privileges on Windows; other platforms ignore the type.
    fs.symlinkSync(outside, path.join(outputsDir, 'queue_link'), 'junction');
    fs.mkdirSync(path.join(outputsDir, 'queue_old', 'queue_nested'));
    fs.utimesSync(path.join(outputsDir, 'queue_old'), old, old);

    assert.deepEqual(listRuns(outputsDir).map((run) => run.id), ['queue_old']);
    assert.deepEqual(preview({ outputRetentionDays: 1 }).runs.map((run) => run.id), ['queue_old']);

    const report = apply({ outputRetentionDays: 1 }, [
      'queue_link', 'queue_notes.txt', '../queue_outside', 'queue_old/queue_nested', 'images', 'queue_old', 'queue_old'
    ]);

    assert.deepEqual(report.removed.map((run) => run.id), ['queue_old']);
    assert.deepEqual(report.skipped, [
      { id: 'queue_link', reason: 'not-found' },
      { id: 'queue_notes.txt', reason: 'not-found' },
      { id: '../queue_outside', reason: 'not-a-run' },
      { id: 'queue_old/queue_nested', reason: 'not-a-run' },
      { id: 'images', reason: 'not-a-run' }
    ]);
    assert.deepEqual(fs.readdirSync(outputsDir).sort(), ['images', 'queue_link', 'queue_notes.txt', 'result.mmd']);
    assert.equal(fs.readFileSync(path.join(outside, 'keep.md'), 'utf-8'), 'not inside outputs');
  });

  it('returns empty results when the outputs folder does not exist', () => {
    const missing = path.join(tempRoot, 'missing');
    assert.deepEqual(previewRetentionCleanup(missing, { maxQueueRuns: 1 }, { nowMs: NOW_MS }).runs, []);
    const report = applyConfirmedCleanup(missing, { maxQueueRuns: 1 }, ['queue_x'], { nowMs: NOW_MS });
    assert.equal(report.removedQueueRuns, 0);
    assert.deepEqual(report.skipped, [{ id: 'queue_x', reason: 'not-found' }]);
  });

  describe('runStartupCleanup', () => {
    it('deletes nothing for a 2.0.x policy that asked for startup cleanup', () => {
      for (let index = 0; index < 45; index += 1) {
        makeQueueRun(`queue_${String(index).padStart(3, '0')}`, 40 + index);
      }
      const result = runStartupCleanup(outputsDir, LEGACY_POLICY, { nowMs: NOW_MS });
      assert.deepEqual(result, { ran: false, startupCleanupNeedsConfirmation: true, preview: null, report: null });
      assert.equal(fs.readdirSync(outputsDir).length, 45);
    });

    it('deletes nothing without a stored policy or with startup cleanup off', () => {
      makeQueueRun('queue_old', 400);
      for (const stored of [null, DEFAULT_RETENTION_POLICY, { ...LEGACY_POLICY, cleanupOnStartup: false }]) {
        assert.equal(runStartupCleanup(outputsDir, stored, { nowMs: NOW_MS }).ran, false);
      }
      assert.ok(exists(path.join(outputsDir, 'queue_old')));
    });

    it('deletes nothing in a results folder other than the confirmed one', () => {
      makeQueueRun('queue_old', 400);
      const stored = confirmedPolicy({ outputRetentionDays: 30, maxQueueRuns: 0 }, path.join(outputsDir, '..', 'other-outputs'));
      const result = runStartupCleanup(outputsDir, stored, { nowMs: NOW_MS });
      assert.deepEqual(result, { ran: false, startupCleanupNeedsConfirmation: true, preview: null, report: null });
      assert.ok(exists(path.join(outputsDir, 'queue_old')));
    });

    it('applies a confirmed policy and reports what it removed', () => {
      makeQueueRun('queue_new', 1);
      makeQueueRun('queue_old', 40, 9);
      const stored = confirmedPolicy({ outputRetentionDays: 30, maxQueueRuns: 0 }, outputsDir);

      const result = runStartupCleanup(outputsDir, stored, { nowMs: NOW_MS });

      assert.equal(result.ran, true);
      assert.deepEqual(result.preview.runs.map((run) => run.id), ['queue_old']);
      assert.deepEqual(result.report.removed, [{ id: 'queue_old', sizeBytes: 9 }]);
      assert.deepEqual(fs.readdirSync(outputsDir), ['queue_new']);
    });
  });
});

describe('getDirectorySize', () => {
  it('sums regular files recursively and returns 0 for a missing folder', () => {
    const tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'deepseek-ocr-size-'));
    try {
      fs.mkdirSync(path.join(tempRoot, 'a', 'b'), { recursive: true });
      fs.writeFileSync(path.join(tempRoot, 'a', 'one.bin'), Buffer.alloc(3));
      fs.writeFileSync(path.join(tempRoot, 'a', 'b', 'two.bin'), Buffer.alloc(4));
      assert.equal(getDirectorySize(tempRoot), 7);
      assert.equal(getDirectorySize(path.join(tempRoot, 'missing')), 0);
    } finally {
      fs.rmSync(tempRoot, { recursive: true, force: true });
    }
  });
});
