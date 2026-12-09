'use strict';

const assert = require('node:assert/strict');
const { describe, it } = require('node:test');

const { RESULT_TEXT_FILES: MAIN_RESULT_TEXT_FILES } = require('../../lib/queue-item-results');
const {
  QUEUE_STATUSES,
  RESULT_TEXT_FILES,
  fileManagerLabel,
  normalizeStatus,
  queueItemActions
} = require('../../ui/queue-items');

const actionsOf = (item, context) => queueItemActions(item, context).map((entry) => entry.action);

describe('queue item actions', () => {
  const completed = {
    id: 3,
    filename: 'scan.png',
    status: 'completed',
    output_dir: '/data/outputs/queue_1/file_001_scan',
    result_files: ['result.mmd', 'raw_tokens.txt']
  };

  it('offers Copy, Open and Show for a completed item with a result', () => {
    assert.deepEqual(actionsOf(completed, { platform: 'darwin' }), ['copy', 'open', 'show']);
    const [copy, open, show] = queueItemActions(completed, { platform: 'darwin' });
    assert.deepEqual(copy, { action: 'copy', label: 'Copy', ariaLabel: 'Copy the text of scan.png' });
    assert.equal(open.ariaLabel, 'Open the results folder of scan.png');
    assert.equal(show.label, 'Show in Finder');
    // Still offered while the queue runs: they only read saved results.
    assert.deepEqual(actionsOf(completed, { queueBusy: true }), ['copy', 'open', 'show']);
  });

  it('names the file manager of each platform', () => {
    assert.equal(fileManagerLabel('darwin'), 'Show in Finder');
    assert.equal(fileManagerLabel('win32'), 'Show in Explorer');
    assert.equal(fileManagerLabel('linux'), 'Show in Folder');
    assert.equal(fileManagerLabel(undefined), 'Show in Folder');
  });

  it('offers Retry and Remove for failed or canceled items only while no run is going', () => {
    const failed = { ...completed, status: 'failed', result_files: [] };
    assert.deepEqual(actionsOf(failed), ['open', 'retry', 'remove']);
    assert.deepEqual(actionsOf(failed, { queueBusy: true }), ['open']);
    assert.deepEqual(actionsOf({ id: 4, filename: 'x.png', status: 'canceled', output_dir: null }), ['retry', 'remove']);
    // A failed item whose uploaded copy is gone cannot run again: Remove is the way out.
    assert.deepEqual(actionsOf({ id: 5, filename: 'x.png', status: 'failed' }), ['retry', 'remove']);
  });

  it('offers Remove for pending items while no run is going, and nothing while processing', () => {
    const pending = { id: 6, filename: 'p.pdf', status: 'pending', output_dir: null, result_files: [] };
    assert.deepEqual(actionsOf(pending), ['remove']);
    assert.deepEqual(actionsOf(pending, { queueBusy: true }), []);
    assert.deepEqual(actionsOf({ ...completed, status: 'processing' }), []);
    assert.deepEqual(actionsOf(completed).includes('remove'), false);
  });

  it('offers no Copy or Show without a result text file', () => {
    assert.deepEqual(actionsOf({ ...completed, result_files: ['raw_tokens.txt'] }), ['open']);
    assert.deepEqual(actionsOf({ ...completed, result_files: ['result.txt'] }), ['copy', 'open', 'show']);
    assert.deepEqual(actionsOf({ ...completed, output_dir: '', result_files: [] }), []);
    assert.deepEqual(actionsOf({ ...completed, result_files: 'result.mmd' }), ['open']);
  });

  it('copes with odd items and statuses', () => {
    assert.deepEqual(queueItemActions(null), []);
    assert.deepEqual(actionsOf({ id: 1, status: 'exploded' }), []);
    assert.equal(normalizeStatus('canceled'), 'canceled');
    assert.equal(normalizeStatus('<b>'), 'unknown');
    assert.deepEqual(QUEUE_STATUSES, ['pending', 'processing', 'completed', 'failed', 'canceled']);
    assert.equal(queueItemActions({ id: 1, status: 'pending', filename: null })[0].ariaLabel, 'Remove  from the queue');
  });

  it('looks for the same result files as main', () => {
    assert.deepEqual([...RESULT_TEXT_FILES], [...MAIN_RESULT_TEXT_FILES]);
  });
});
