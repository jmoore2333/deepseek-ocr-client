'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { describe, it } = require('node:test');

const {
  INPUT_EXTENSIONS,
  INPUT_MIME_TYPES,
  describeSupportedInputTypes,
  getInputDialogFilters,
  getInputMimeType
} = require('../../lib/input-types');

const ROOT = path.join(__dirname, '..', '..');

describe('input types', () => {
  it('lists the images and PDFs the backend accepts', () => {
    assert.deepEqual(INPUT_EXTENSIONS, ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp', '.pdf']);
    // backend/ocr_inputs.py checks the same extensions.
    const backend = fs.readFileSync(path.join(ROOT, 'backend', 'ocr_inputs.py'), 'utf-8');
    const imageSet = backend.match(/IMAGE_EXTENSIONS = frozenset\(\{([^}]*)\}\)/)[1];
    const backendExtensions = [...imageSet.matchAll(/'(\.[a-z]+)'/g)].map((match) => match[1]).concat(['.pdf']);
    assert.deepEqual([...backendExtensions].sort(), [...INPUT_EXTENSIONS].sort());
  });

  it('gives each file its MIME type', () => {
    assert.equal(getInputMimeType('/scans/Page 1.JPG'), 'image/jpeg');
    assert.equal(getInputMimeType('C:\\scans\\report.pdf'), 'application/pdf');
    for (const name of ['notes.txt', 'archive', '', null, 'x.constructor', 'x.__proto__']) {
      assert.equal(getInputMimeType(name), 'application/octet-stream', String(name));
    }
    assert.equal(Object.isFrozen(INPUT_MIME_TYPES), true);
  });

  it('builds the dialog filter and the renderer answer from the same list', () => {
    assert.deepEqual(getInputDialogFilters(), [
      { name: 'Images and PDFs', extensions: ['jpg', 'jpeg', 'png', 'gif', 'bmp', 'webp', 'pdf'] }
    ]);
    const answer = describeSupportedInputTypes();
    assert.deepEqual(answer, { extensions: [...INPUT_EXTENSIONS] });
    answer.extensions.push('.exe');
    assert.equal(INPUT_EXTENSIONS.includes('.exe'), false);
  });

  it('is the only list in main.js', () => {
    const main = fs.readFileSync(path.join(ROOT, 'main.js'), 'utf-8');
    assert.doesNotMatch(main, /'webp'|'\.webp'/);
  });
});
