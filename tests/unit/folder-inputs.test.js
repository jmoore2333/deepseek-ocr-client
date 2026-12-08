'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const net = require('node:net');
const os = require('node:os');
const path = require('node:path');
const { afterEach, beforeEach, describe, it } = require('node:test');

const { classifyFolderEntries } = require('../../lib/folder-inputs');

const SUPPORTED = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp', '.pdf'];

describe('classifyFolderEntries', () => {
  let folder;

  beforeEach(() => {
    folder = fs.mkdtempSync(path.join(os.tmpdir(), 'deepseek-ocr-folder-'));
  });

  afterEach(() => {
    fs.rmSync(folder, { recursive: true, force: true });
  });

  function classify() {
    return classifyFolderEntries(fs.readdirSync(folder, { withFileTypes: true }), SUPPORTED);
  }

  it('queues only regular, visible files with a supported extension', () => {
    for (const name of ['scan.png', 'report.PDF', 'b.jpeg', '._scan.png', '._report.pdf', '.hidden.png', '.DS_Store', 'notes.txt', 'noext']) {
      fs.writeFileSync(path.join(folder, name), 'x');
    }
    fs.mkdirSync(path.join(folder, 'sub.png'));
    fs.mkdirSync(path.join(folder, '.git'));

    const result = classify();

    assert.deepEqual(result.files, ['b.jpeg', 'report.PDF', 'scan.png']);
    assert.equal(result.skippedFolders, 1);
    assert.deepEqual(
      result.skipped.sort((a, b) => a.name.localeCompare(b.name)),
      [
        { name: '._report.pdf', reason: 'hidden' },
        { name: '._scan.png', reason: 'hidden' },
        { name: '.DS_Store', reason: 'hidden' },
        { name: '.hidden.png', reason: 'hidden' },
        { name: 'noext', reason: 'unsupported-type' },
        { name: 'notes.txt', reason: 'unsupported-type' }
      ]
    );
  });

  it('skips symlinks and other non-regular entries', { skip: process.platform === 'win32' }, async () => {
    const target = path.join(folder, 'real.png');
    fs.writeFileSync(target, 'x');
    fs.symlinkSync(target, path.join(folder, 'link.png'));
    const server = net.createServer();
    const socketPath = path.join(folder, 'sock.png');
    await new Promise((resolve) => server.listen(socketPath, resolve));
    try {
      const result = classify();
      assert.deepEqual(result.files, ['real.png']);
      assert.deepEqual(
        result.skipped.sort((a, b) => a.name.localeCompare(b.name)),
        [
          { name: 'link.png', reason: 'not-a-file' },
          { name: 'sock.png', reason: 'not-a-file' }
        ]
      );
    } finally {
      await new Promise((resolve) => server.close(resolve));
    }
  });

  it('handles an empty folder and missing arguments', () => {
    assert.deepEqual(classify(), { files: [], skipped: [], skippedFolders: 0 });
    assert.deepEqual(classifyFolderEntries(undefined, undefined), { files: [], skipped: [], skippedFolders: 0 });
  });
});
