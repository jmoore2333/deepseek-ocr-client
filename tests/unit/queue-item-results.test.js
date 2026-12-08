'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { after, before, describe, it } = require('node:test');

const { RESULT_TEXT_FILES, findQueueItem, resolveQueueItemResult } = require('../../lib/queue-item-results');

describe('findQueueItem', () => {
  const status = { items: [{ id: 1, filename: 'a.png' }, null, 'x', { id: 2, filename: 'b.png' }] };

  it('finds an item by its numeric id only', () => {
    assert.equal(findQueueItem(status, 2).filename, 'b.png');
    assert.equal(findQueueItem(status, 3), null);
    assert.equal(findQueueItem(status, '1'), null);
  });

  it('copes with a missing or odd status body', () => {
    for (const body of [null, undefined, {}, { items: 'nope' }, { items: [null] }]) {
      assert.equal(findQueueItem(body, 1), null, JSON.stringify(body));
    }
  });
});

describe('resolveQueueItemResult', () => {
  let root;
  let outputsDir;
  let itemDir;

  before(() => {
    root = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'queue-item-results-')));
    outputsDir = path.join(root, 'outputs');
    itemDir = path.join(outputsDir, 'queue_20261208_101500_123', 'file_001_scan');
    fs.mkdirSync(itemDir, { recursive: true });
    fs.writeFileSync(path.join(itemDir, 'result.mmd'), '# Scan');
    fs.writeFileSync(path.join(itemDir, 'raw_tokens.txt'), 'tokens');
  });

  after(() => {
    fs.rmSync(root, { recursive: true, force: true });
  });

  const resolve = (item, options = {}) => resolveQueueItemResult(item, { outputsDir, ...options });
  const completed = (overrides = {}) => ({
    id: 1,
    status: 'completed',
    output_dir: itemDir,
    result_files: ['result.mmd', 'raw_tokens.txt'],
    ...overrides
  });

  it('names the item folder and its result text file', () => {
    assert.deepEqual(resolve(completed()), { folder: itemDir });
    assert.deepEqual(resolve(completed(), { needFile: true }), { folder: itemDir, file: path.join(itemDir, 'result.mmd') });
    assert.deepEqual(RESULT_TEXT_FILES, ['result.mmd', 'result.txt']);
  });

  it('takes result.txt for the other prompt types, and never another file', () => {
    const textDir = path.join(outputsDir, 'queue_20261208_101500_123', 'file_002_text');
    fs.mkdirSync(textDir);
    fs.writeFileSync(path.join(textDir, 'result.txt'), 'plain');
    fs.writeFileSync(path.join(textDir, 'metadata.json'), '{}');
    const item = completed({ output_dir: textDir, result_files: ['result.txt', 'raw_tokens.txt'] });
    assert.equal(resolve(item, { needFile: true }).file, path.join(textDir, 'result.txt'));
    const other = resolve(completed({ output_dir: textDir, result_files: ['metadata.json', '../../etc/passwd'] }), { needFile: true });
    assert.equal(other.errorCode, 'no_results');
  });

  it('explains an unknown item or one without results', () => {
    assert.equal(resolve(null).errorCode, 'not_found');
    assert.match(resolve(null).error, /no longer in the queue/);
    for (const outputDir of [null, undefined, '', 42]) {
      assert.equal(resolve(completed({ output_dir: outputDir })).errorCode, 'no_results', String(outputDir));
    }
    // A failed item has a folder but no result file.
    const failed = completed({ status: 'failed', result_files: [] });
    assert.deepEqual(resolve(failed), { folder: itemDir });
    assert.equal(resolve(failed, { needFile: true }).errorCode, 'no_results');
  });

  it('refuses folders outside the outputs folder, and the outputs folder itself', () => {
    for (const outputDir of [outputsDir, root, `${outputsDir}-old/queue_1`, `${itemDir}/../../..`, 'outputs/queue_1', '/']) {
      assert.equal(resolve(completed({ output_dir: outputDir })).errorCode, 'folder_missing', outputDir);
    }
  });

  it('reports a folder or file that was removed', () => {
    const gone = path.join(outputsDir, 'queue_20261208_101500_123', 'file_009_gone');
    assert.equal(resolve(completed({ output_dir: gone })).errorCode, 'folder_missing');
    const emptyDir = path.join(outputsDir, 'queue_20261208_101500_123', 'file_003_empty');
    fs.mkdirSync(emptyDir);
    assert.equal(resolve(completed({ output_dir: emptyDir }), { needFile: true }).errorCode, 'file_missing');
    const fileInstead = path.join(itemDir, 'raw_tokens.txt');
    assert.equal(resolve(completed({ output_dir: fileInstead })).errorCode, 'folder_missing');
  });

  it('does not follow links to leave the outputs folder', { skip: process.platform === 'win32' }, () => {
    const outside = path.join(root, 'outside');
    fs.mkdirSync(outside);
    fs.writeFileSync(path.join(outside, 'result.mmd'), 'secret');
    // The item folder itself is a link.
    const linkedItem = path.join(outputsDir, 'queue_20261208_101500_123', 'file_004_link');
    fs.symlinkSync(outside, linkedItem);
    assert.equal(resolve(completed({ output_dir: linkedItem })).errorCode, 'folder_missing');
    // A parent folder is a link.
    const linkedRun = path.join(outputsDir, 'queue_linked');
    fs.symlinkSync(root, linkedRun);
    assert.equal(resolve(completed({ output_dir: path.join(linkedRun, 'outside') })).errorCode, 'folder_missing');
    // The result file is a link.
    const linkDir = path.join(outputsDir, 'queue_20261208_101500_123', 'file_005_file_link');
    fs.mkdirSync(linkDir);
    fs.symlinkSync(path.join(outside, 'result.mmd'), path.join(linkDir, 'result.mmd'));
    assert.equal(resolve(completed({ output_dir: linkDir }), { needFile: true }).errorCode, 'file_missing');
  });

  it('compares Windows paths without regard to case', () => {
    const calls = [];
    const fsApi = {
      lstatSync(target) {
        calls.push(['lstat', target]);
        return { isSymbolicLink: () => false, isDirectory: () => !target.endsWith('.mmd'), isFile: () => target.endsWith('.mmd') };
      },
      realpathSync: (target) => target
    };
    const item = completed({ output_dir: 'C:\\Users\\Ann\\AppData\\Roaming\\deepseek\\outputs\\queue_1\\file_001_scan' });
    const outcome = resolveQueueItemResult(item, {
      outputsDir: 'c:\\users\\ann\\appdata\\roaming\\deepseek\\Outputs',
      needFile: true,
      platform: 'win32',
      fsApi
    });
    assert.equal(outcome.file, 'C:\\Users\\Ann\\AppData\\Roaming\\deepseek\\outputs\\queue_1\\file_001_scan\\result.mmd');
    const outside = resolveQueueItemResult(completed({ output_dir: 'D:\\outputs\\queue_1' }), {
      outputsDir: 'C:\\outputs', platform: 'win32', fsApi
    });
    assert.equal(outside.errorCode, 'folder_missing');
  });
});
