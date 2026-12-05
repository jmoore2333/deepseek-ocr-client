'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { afterEach, beforeEach, describe, it } = require('node:test');

const {
  DEFAULT_RETENTION_POLICY,
  applyRetentionPolicy,
  getDirectorySize,
  normalizeRetentionPolicy
} = require('../../lib/retention');

const DAY_MS = 24 * 60 * 60 * 1000;
const NOW_MS = Date.parse('2026-06-01T12:00:00Z');

function exists(filePath) {
  return Boolean(fs.lstatSync(filePath, { throwIfNoEntry: false }));
}

describe('normalizeRetentionPolicy', () => {
  it('defaults to keeping everything and no startup cleanup', () => {
    assert.deepEqual(DEFAULT_RETENTION_POLICY, {
      outputRetentionDays: 0,
      maxQueueRuns: 0,
      downloadCacheRetentionDays: 0,
      cleanupOnStartup: false
    });
    for (const input of [undefined, null, {}, [], 'policy', 42]) {
      assert.deepEqual(normalizeRetentionPolicy(input), DEFAULT_RETENTION_POLICY);
    }
  });

  it('accepts 0 (unlimited) for days and runs', () => {
    assert.deepEqual(
      normalizeRetentionPolicy({ outputRetentionDays: 0, maxQueueRuns: 0, downloadCacheRetentionDays: 0, cleanupOnStartup: true }),
      { outputRetentionDays: 0, maxQueueRuns: 0, downloadCacheRetentionDays: 0, cleanupOnStartup: true }
    );
  });

  it('respects a saved policy as-is', () => {
    const saved = { outputRetentionDays: 30, maxQueueRuns: 40, downloadCacheRetentionDays: 30, cleanupOnStartup: true };
    assert.deepEqual(normalizeRetentionPolicy(saved), saved);
  });

  it('clamps out-of-range numbers and parses numeric strings', () => {
    assert.deepEqual(
      normalizeRetentionPolicy({ outputRetentionDays: -5, maxQueueRuns: 5000, downloadCacheRetentionDays: '12', cleanupOnStartup: false }),
      { outputRetentionDays: 0, maxQueueRuns: 1000, downloadCacheRetentionDays: 12, cleanupOnStartup: false }
    );
    assert.equal(normalizeRetentionPolicy({ outputRetentionDays: 99999 }).outputRetentionDays, 3650);
  });

  it('falls back to defaults for values that are not numbers or booleans', () => {
    assert.deepEqual(
      normalizeRetentionPolicy({ outputRetentionDays: 'soon', maxQueueRuns: null, cleanupOnStartup: 'true' }),
      DEFAULT_RETENTION_POLICY
    );
  });
});

describe('applyRetentionPolicy', () => {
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

  beforeEach(() => {
    tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'deepseek-ocr-retention-'));
    outputsDir = path.join(tempRoot, 'outputs');
    fs.mkdirSync(outputsDir);
  });

  afterEach(() => {
    fs.rmSync(tempRoot, { recursive: true, force: true });
  });

  it('removes nothing under the default policy', () => {
    const runs = [makeQueueRun('queue_old', 400), makeQueueRun('queue_new', 1)];

    const report = applyRetentionPolicy(outputsDir, DEFAULT_RETENTION_POLICY, { nowMs: NOW_MS });

    assert.equal(report.removedQueueRuns, 0);
    assert.deepEqual(report.policy, DEFAULT_RETENTION_POLICY);
    assert.ok(runs.every(exists));
  });

  it('keeps only the newest maxQueueRuns runs', () => {
    const newest = makeQueueRun('queue_c', 1, 7);
    const middle = makeQueueRun('queue_a', 2, 7);
    const oldest = makeQueueRun('queue_b', 3, 5);

    const report = applyRetentionPolicy(outputsDir, { maxQueueRuns: 2 }, { nowMs: NOW_MS });

    assert.equal(report.removedQueueRuns, 1);
    assert.equal(report.removedQueueBytes, 5);
    assert.deepEqual(report.errors, []);
    assert.ok(exists(newest) && exists(middle));
    assert.equal(exists(oldest), false);
  });

  it('removes runs older than outputRetentionDays', () => {
    const recent = makeQueueRun('queue_recent', 29);
    const expired = makeQueueRun('queue_expired', 31);

    const report = applyRetentionPolicy(outputsDir, { outputRetentionDays: 30 }, { nowMs: NOW_MS });

    assert.equal(report.removedQueueRuns, 1);
    assert.ok(exists(recent));
    assert.equal(exists(expired), false);
  });

  it('applies both limits together without counting a run twice', () => {
    makeQueueRun('queue_1', 1);
    makeQueueRun('queue_2', 2);
    makeQueueRun('queue_3', 40);
    makeQueueRun('queue_4', 50);

    const report = applyRetentionPolicy(outputsDir, { outputRetentionDays: 30, maxQueueRuns: 1 }, { nowMs: NOW_MS });

    assert.equal(report.removedQueueRuns, 3);
    assert.deepEqual(fs.readdirSync(outputsDir), ['queue_1']);
  });

  it('only touches queue_* folders in the outputs folder', () => {
    makeQueueRun('queue_old', 100);
    fs.mkdirSync(path.join(outputsDir, 'images'));
    fs.writeFileSync(path.join(outputsDir, 'result.mmd'), 'single result');
    fs.writeFileSync(path.join(outputsDir, 'queue_notes.txt'), 'a file, not a run');
    const outside = path.join(tempRoot, 'outside-run');
    fs.mkdirSync(outside);
    fs.writeFileSync(path.join(outside, 'keep.md'), 'not inside outputs');
    // A junction needs no privileges on Windows; other platforms ignore the type.
    fs.symlinkSync(outside, path.join(outputsDir, 'queue_link'), 'junction');

    const report = applyRetentionPolicy(outputsDir, { maxQueueRuns: 0, outputRetentionDays: 1 }, { nowMs: NOW_MS });

    assert.equal(report.removedQueueRuns, 1);
    assert.deepEqual(fs.readdirSync(outputsDir).sort(), ['images', 'queue_link', 'queue_notes.txt', 'result.mmd']);
    assert.equal(fs.readFileSync(path.join(outside, 'keep.md'), 'utf-8'), 'not inside outputs');
  });

  it('never prunes download caches, whatever downloadCacheRetentionDays says', () => {
    const uvCacheFile = path.join(tempRoot, 'python_env', 'uv-cache', 'archive-v0', 'wheel.whl');
    fs.mkdirSync(path.dirname(uvCacheFile), { recursive: true });
    fs.writeFileSync(uvCacheFile, 'wheel');
    const old = new Date(NOW_MS - (365 * DAY_MS));
    fs.utimesSync(uvCacheFile, old, old);

    const report = applyRetentionPolicy(outputsDir, { downloadCacheRetentionDays: 30 }, { nowMs: NOW_MS });

    assert.equal(report.removedCacheFiles, 0);
    assert.equal(report.removedCacheBytes, 0);
    assert.ok(exists(uvCacheFile));
  });

  it('returns an empty report when the outputs folder does not exist', () => {
    const report = applyRetentionPolicy(path.join(tempRoot, 'missing'), { maxQueueRuns: 1 }, { nowMs: NOW_MS });
    assert.equal(report.removedQueueRuns, 0);
    assert.deepEqual(report.errors, []);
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
