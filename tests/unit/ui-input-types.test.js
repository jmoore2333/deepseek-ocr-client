'use strict';

const assert = require('node:assert/strict');
const { describe, it } = require('node:test');

const { INPUT_EXTENSIONS } = require('../../lib/input-types');
const {
  NAMES_SHOWN,
  describeSkippedUploads,
  describeTypeList,
  describeUnsupportedFiles,
  isSupportedName,
  partitionByType
} = require('../../ui/input-types');

describe('ui input types', () => {
  it('names the supported types from main\'s list', () => {
    assert.equal(describeTypeList(INPUT_EXTENSIONS), 'JPG, JPEG, PNG, GIF, BMP, WEBP or PDF');
    assert.equal(describeTypeList(['.pdf']), 'PDF');
    assert.equal(describeTypeList([]), '');
  });

  it('accepts files by extension, whatever its case', () => {
    for (const name of ['scan.PNG', 'Invoice 100%.pdf', 'C:\\scans\\page.jpeg', 'фото.webp']) {
      assert.equal(isSupportedName(name, INPUT_EXTENSIONS), true, name);
    }
    for (const name of ['notes.txt', 'archive', '.png', '', null, 'scan.png.exe', 'folder.d']) {
      assert.equal(isSupportedName(name, INPUT_EXTENSIONS), false, String(name));
    }
    assert.equal(isSupportedName('scan.png', []), false);
  });

  it('splits dropped files and keeps their order', () => {
    const files = [{ name: 'a.png' }, { name: 'notes.txt' }, { name: 'b.PDF' }, { name: 'c.docx' }];
    const { accepted, rejected } = partitionByType(files, INPUT_EXTENSIONS);
    assert.deepEqual(accepted.map((file) => file.name), ['a.png', 'b.PDF']);
    assert.deepEqual(rejected.map((file) => file.name), ['notes.txt', 'c.docx']);
    assert.deepEqual(partitionByType(null, INPUT_EXTENSIONS), { accepted: [], rejected: [] });
    const byPath = partitionByType(['/x/a.gif', '/x/b.zip'], INPUT_EXTENSIONS, (item) => item);
    assert.deepEqual(byPath, { accepted: ['/x/a.gif'], rejected: ['/x/b.zip'] });
  });

  it('reports unsupported files by count and name', () => {
    assert.equal(describeUnsupportedFiles([], INPUT_EXTENSIONS), '');
    assert.equal(describeUnsupportedFiles(['notes.txt'], ['.png', '.pdf']), 'Skipped 1 file that is not PNG or PDF: notes.txt.');
    const many = Array.from({ length: NAMES_SHOWN + 2 }, (_, index) => `file${index}.txt`);
    const text = describeUnsupportedFiles(many, ['.pdf']);
    assert.match(text, /^Skipped 7 files that are not PDF: file0\.txt, file1\.txt, file2\.txt, file3\.txt, file4\.txt, and 2 more\.$/);
    assert.match(describeUnsupportedFiles(['x'.repeat(200)], ['.pdf']), /x…: |x…\.$/);
  });

  it('reports files main or the backend skipped, with a short reason', () => {
    assert.equal(describeSkippedUploads(undefined), '');
    assert.equal(describeSkippedUploads([]), '');
    const text = describeSkippedUploads([
      { filename: 'notes.txt', reason: 'Unsupported file type ".txt".', error_code: 'unsupported_file' },
      { filename: 'locked.pdf', reason: 'The PDF is encrypted.', error_code: 'pdf_invalid' },
      { filename: 'late.png', reason: 'The queue is full; this file was not added.', error_code: 'too_large' },
      { filename: 'huge.png', reason: 'The image has 400000000 pixels.', error_code: 'too_large' },
      { filename: 'range.pdf', reason: 'Page 9 is out of range (1-3)', error_code: 'invalid_parameter' }
    ]);
    assert.equal(text, 'Skipped 5 files: notes.txt (not an image or PDF), locked.pdf (unreadable or password-protected PDF), ' +
      'late.png (the queue is full), huge.png (too large), range.pdf (Page 9 is out of range (1-3)).');
    const more = describeSkippedUploads(Array.from({ length: 8 }, (_, index) => ({ filename: `${index}.bmp`, error_code: 'file_missing' })));
    assert.match(more, /^Skipped 8 files: 0\.bmp \(file not found\), .*, and 3 more\.$/);
    assert.equal(describeSkippedUploads([{ error_code: 'mystery' }, null]), 'Skipped 1 file: Unnamed file (not added).');
  });
});
