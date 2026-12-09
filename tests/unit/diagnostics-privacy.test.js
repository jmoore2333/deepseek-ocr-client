'use strict';

const assert = require('node:assert/strict');
const { describe, it } = require('node:test');

const {
  OMITTED_MARKER,
  collectFileNames,
  createRedactor,
  sanitizeBackendDiagnostics
} = require('../../lib/diagnostics-privacy');

const KEY = Buffer.alloc(16, 7);
const ID = /<file:[0-9a-f]{8}>/;

function idOf(text) {
  return text.match(ID)?.[0];
}

describe('createRedactor: file names', () => {
  it('replaces known document names and their stems with one stable id', () => {
    const redactor = createRedactor({ fileNames: ['/Users/alice/Documents/Q3 Board Deck.pdf'], key: KEY });
    const line = redactor.text('Processing [1/1] Q3 Board Deck.pdf (page 2/3) -> outputs/queue_1/file_001_Q3 Board Deck/result.md');
    assert.doesNotMatch(line, /Board Deck/);
    const ids = line.match(new RegExp(ID.source, 'g'));
    assert.equal(ids.length, 2);
    assert.equal(ids[0], ids[1]);
    assert.match(line, /Processing \[1\/1\] <file:[0-9a-f]{8}>\.pdf \(page 2\/3\)/);
    assert.match(line, /file_001_<file:[0-9a-f]{8}>\/result\.md$/);
    assert.equal(idOf(redactor.text('Q3 Board Deck.pdf')), ids[0]);
  });

  it('uses a different id per bundle key', () => {
    const first = createRedactor({ fileNames: ['scan.pdf'], key: Buffer.alloc(16, 1) }).text('scan.pdf');
    const second = createRedactor({ fileNames: ['scan.pdf'], key: Buffer.alloc(16, 2) }).text('scan.pdf');
    assert.notEqual(first, second);
  });

  it('hashes any other image or PDF name, with a lower-case extension', () => {
    const redactor = createRedactor({ key: KEY });
    assert.match(redactor.text('opened IMG_0042.JPG and tax-return_2025.pdf'), /^opened <file:[0-9a-f]{8}>\.jpg and <file:[0-9a-f]{8}>\.pdf$/);
    assert.match(redactor.text('"filename": "contract.TIFF"'), /^"filename": "<file:[0-9a-f]{8}>\.tiff"$/);
  });

  it('leaves code, versions and look-alikes alone', () => {
    const redactor = createRedactor({ fileNames: ['a.png'], key: KEY });
    for (const text of ['torch 2.6.0 with mps', 'module.pdfx', 'cache.json', 'a stands alone', 'the png format']) {
      assert.equal(redactor.text(text), text);
    }
    assert.match(redactor.text('a.png'), /^<file:[0-9a-f]{8}>\.png$/);
  });

  it('does not treat a short or numeric stem as a name', () => {
    const redactor = createRedactor({ fileNames: ['ab.png', '2024.pdf'], key: KEY });
    assert.equal(redactor.text('ab 2024'), 'ab 2024');
  });

  it('never re-matches a replacement', () => {
    const redactor = createRedactor({ fileNames: ['file.png', 'file'], key: KEY });
    assert.match(redactor.text('file.png'), /^<file:[0-9a-f]{8}>\.png$/);
  });
});

describe('createRedactor: home folder and secrets', () => {
  it('replaces the home folder on macOS, ignoring case, but not a longer sibling', () => {
    const redactor = createRedactor({ homeDir: '/Users/alice', platform: 'darwin', key: KEY });
    assert.equal(redactor.text('data at /Users/alice/Library/x'), 'data at ~/Library/x');
    assert.equal(redactor.text('"/users/ALICE"'), '"~"');
    assert.equal(redactor.text('/Users/alice2/x'), '/Users/alice2/x');
    assert.equal(redactor.text('/Users/alice'), '~');
  });

  it('is case-sensitive on Linux', () => {
    const redactor = createRedactor({ homeDir: '/home/alice', platform: 'linux', key: KEY });
    assert.equal(redactor.text('/home/alice/.cache'), '~/.cache');
    assert.equal(redactor.text('/home/ALICE/.cache'), '/home/ALICE/.cache');
  });

  it('handles Windows paths with either separator and as escaped JSON', () => {
    const redactor = createRedactor({ homeDir: 'C:\\Users\\Alice', platform: 'win32', key: KEY });
    assert.equal(redactor.text('C:\\Users\\Alice\\AppData\\Local'), '~\\AppData\\Local');
    assert.equal(redactor.text('c:/users/alice/Desktop'), '~/Desktop');
    assert.equal(redactor.text('{"path": "C:\\\\Users\\\\Alice\\\\Desktop"}'), '{"path": "~\\\\Desktop"}');
  });

  it('removes secrets of a meaningful length', () => {
    const token = 'f'.repeat(64);
    const redactor = createRedactor({ secrets: [token, 'short', null], key: KEY });
    assert.equal(redactor.text(`header ${token}!`), 'header <redacted>!');
    assert.equal(redactor.text('short'), 'short');
  });

  it('redacts strings anywhere in a value and keeps other types', () => {
    const redactor = createRedactor({ homeDir: '/home/alice', platform: 'linux', fileNames: ['memo.pdf'], key: KEY });
    const result = redactor.value({
      paths: ['/home/alice/memo.pdf', 42, null, true],
      nested: { file: 'memo.pdf', count: 3 }
    });
    assert.match(result.paths[0], /^~\/<file:[0-9a-f]{8}>\.pdf$/);
    assert.deepEqual(result.paths.slice(1), [42, null, true]);
    assert.match(result.nested.file, /^<file:[0-9a-f]{8}>\.pdf$/);
    assert.equal(result.nested.count, 3);
  });
});

describe('sanitizeBackendDiagnostics', () => {
  it('drops the log tail and replaces document content', () => {
    const sanitized = sanitizeBackendDiagnostics({
      model: { loaded: true },
      progress: { status: 'processing', raw_token_stream: 'Dear Mr. Smith', current_page_image: '/tmp/page_1.png', chars_generated: 14 },
      queue: { items: [{ filename: 'memo.pdf', result: 'Dear Mr. Smith', page_texts: ['a'] }, { filename: 'x.pdf', result: '' }] },
      logs_tail: ['secret line']
    });
    assert.deepEqual(sanitized, {
      model: { loaded: true },
      progress: { status: 'processing', raw_token_stream: OMITTED_MARKER, current_page_image: OMITTED_MARKER, chars_generated: 14 },
      queue: { items: [{ filename: 'memo.pdf', result: OMITTED_MARKER, page_texts: OMITTED_MARKER }, { filename: 'x.pdf', result: '' }] }
    });
  });

  it('passes through non-objects', () => {
    assert.equal(sanitizeBackendDiagnostics(null), null);
    assert.equal(sanitizeBackendDiagnostics(undefined), null);
    assert.equal(sanitizeBackendDiagnostics('error'), 'error');
  });
});

describe('collectFileNames', () => {
  it('finds names and paths in queue items and the current file', () => {
    const names = collectFileNames({
      queue: {
        items: [{ filename: 'a.pdf' }, { filename: 'b.png', temp_path: '/tmp/x/b.png' }],
        current_file: { filename: 'a.pdf', image_path: '/data/outputs/page_1.png' }
      },
      progress: { current_image_path: '' }
    });
    assert.deepEqual([...names].sort(), ['/data/outputs/page_1.png', '/tmp/x/b.png', 'a.pdf', 'b.png']);
    assert.deepEqual([...collectFileNames(null)], []);
  });
});
