'use strict';

const assert = require('node:assert/strict');
const { describe, it } = require('node:test');

const {
  describeCleanupReport,
  describePreview,
  describeRetentionLimits,
  describeStartupCleanup,
  describeStartupNotices,
  formatLimit
} = require('../../ui/retention-view');
const { summarizeQueueRun } = require('../../ui/queue-summary');

const PREVIEW = {
  outputsDir: '/data/outputs',
  criteria: { outputRetentionDays: 30, maxQueueRuns: 1 },
  unlimited: false,
  scannedRuns: 3,
  keptRuns: 1,
  totalBytes: 3 * 1024 * 1024,
  runs: [
    { id: 'queue_20260101_000000', modifiedAt: '2026-01-01T00:00:00.000Z', sizeBytes: 1024 * 1024, reasons: ['older-than-limit'] },
    { id: 'queue_20260102_000000', modifiedAt: '2026-01-02T00:00:00.000Z', sizeBytes: 2 * 1024 * 1024, reasons: ['older-than-limit', 'beyond-run-limit'] }
  ]
};

describe('retention wording', () => {
  it('shows 0 as Unlimited', () => {
    assert.equal(formatLimit(0, 'day'), 'Unlimited');
    assert.equal(formatLimit(30, 'day'), '30 days');
    assert.equal(formatLimit(1, 'run'), '1 run');
    assert.match(describeRetentionLimits({ outputRetentionDays: 0, maxQueueRuns: 0 }), /^Unlimited/);
    assert.equal(
      describeRetentionLimits({ outputRetentionDays: 30, maxQueueRuns: 40 }),
      'Cleanup deletes queue runs older than 30 days, and runs beyond the newest 40 runs.'
    );
  });

  it('lists every run of a preview with date, size and reason', () => {
    const view = describePreview(PREVIEW);
    assert.equal(view.empty, false);
    assert.equal(view.heading, 'Delete 2 queue runs?');
    assert.deepEqual(view.rows.map((row) => [row.id, row.size]), [
      ['queue_20260101_000000', '1.0 MB'],
      ['queue_20260102_000000', '2.0 MB']
    ]);
    assert.equal(view.rows[1].reason, 'Older than 30 days; Beyond the newest 1 run');
    assert.ok(view.rows[0].date);
    assert.equal(view.total, '2 runs, 3.0 MB in total. 1 run will be kept.');
    assert.equal(view.confirmLabel, 'Delete 2 runs');
    assert.match(view.intro, /\/data\/outputs/);
  });

  it('says when nothing would be deleted', () => {
    assert.equal(describePreview({ ...PREVIEW, runs: [] }).empty, true);
    assert.match(describePreview({ ...PREVIEW, unlimited: true }).intro, /unlimited/);
  });

  it('states what startup cleanup deletes at every launch', () => {
    const text = describeStartupCleanup({ outputRetentionDays: 30, maxQueueRuns: 40 }, '/data/outputs', PREVIEW);
    assert.equal(text.allowed, true);
    assert.match(text.body, /Every time the app starts, it will permanently delete the queue result folders \(queue_…\) in \/data\/outputs that are older than 30 days, and the runs beyond the newest 40 runs/);
    assert.equal(text.now, 'Right now that would delete 2 runs (3.0 MB).');
    assert.equal(describeStartupCleanup({ outputRetentionDays: 0, maxQueueRuns: 0 }, '/x').allowed, false);
  });

  it('reports removed, kept and failed runs', () => {
    assert.equal(
      describeCleanupReport({
        removedQueueRuns: 1,
        removedQueueBytes: 2048,
        skipped: [{ id: 'queue_b', reason: 'no-longer-matches' }],
        errors: [{ id: 'queue_c', message: 'EBUSY' }]
      }),
      'Deleted 1 queue run (2.0 KB). Kept 1 run (changed since the preview). 1 run could not be deleted.'
    );
  });
});

describe('summarizeQueueRun', () => {
  it('never prints "null" when no results folder was created', () => {
    const summary = summarizeQueueRun({ queue_folder: null, completed: 0, failed: 0, total: 0, canceled: false, results: [] });
    assert.equal(summary.location, null);
    assert.equal(summary.title, 'Nothing to process');
    assert.match(summary.note, /no results folder was created/);
    const shown = [summary.title, summary.note, ...summary.rows.flatMap((row) => [row.label, row.value])];
    assert.ok(shown.every((text) => !text.includes('null')), shown.join(' | '));
  });

  it('summarizes a finished run with its folder, failures and retention note', () => {
    const summary = summarizeQueueRun(
      { queue_folder: '/data/outputs/queue_1', completed: 2, failed: 1, total: 3, canceled: false },
      { outputRetentionDays: 0, maxQueueRuns: 0 }
    );
    assert.equal(summary.title, 'Queue finished with errors');
    assert.equal(summary.tone, 'error');
    assert.equal(summary.location, '/data/outputs/queue_1');
    assert.deepEqual(summary.rows.find((row) => row.label === 'Failed'), { label: 'Failed', value: '1', tone: 'error' });
    assert.match(summary.note, /kept until you delete them/);
  });

  it('marks a canceled run', () => {
    const summary = summarizeQueueRun({ queue_folder: '/q', completed: 1, failed: 0, total: 1, canceled: true });
    assert.equal(summary.title, 'Queue stopped');
    assert.ok(summary.rows.some((row) => row.label === 'Canceled'));
  });
});

describe('describeStartupNotices', () => {
  it('says nothing when startup cleanup neither waits for confirmation nor deleted anything', () => {
    assert.deepEqual(describeStartupNotices(null), []);
    assert.deepEqual(describeStartupNotices({}), []);
    assert.deepEqual(describeStartupNotices({
      startupCleanupNeedsConfirmation: false,
      lastStartupCleanup: { removedQueueRuns: 0, removedQueueBytes: 0, skipped: [], errors: [] }
    }), []);
  });

  it('warns that a startup cleanup from an older version is paused and deleted nothing', () => {
    const [notice, ...rest] = describeStartupNotices({ startupCleanupNeedsConfirmation: true, lastStartupCleanup: null });
    assert.deepEqual(rest, []);
    assert.equal(notice.tone, 'warning');
    assert.match(notice.title, /paused/);
    assert.match(notice.text, /nothing was deleted at startup/);
    assert.match(notice.text, /Advanced mode/);
  });

  it('reports what a confirmed startup cleanup deleted, and failures', () => {
    const [deleted] = describeStartupNotices({
      startupCleanupNeedsConfirmation: false,
      lastStartupCleanup: { removedQueueRuns: 3, removedQueueBytes: 3 * 1024 * 1024, skipped: [], errors: [] }
    });
    assert.deepEqual(deleted, { tone: 'info', title: 'Cleanup at startup', text: 'Deleted 3 queue runs (3.0 MB).' });

    const [failed] = describeStartupNotices({
      lastStartupCleanup: { removedQueueRuns: 0, removedQueueBytes: 0, skipped: [], errors: [{ id: 'queue_1', message: 'EBUSY' }] }
    });
    assert.match(failed.text, /1 run could not be deleted/);
  });
});
