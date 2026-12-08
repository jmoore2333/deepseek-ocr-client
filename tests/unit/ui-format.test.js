'use strict';

const assert = require('node:assert/strict');
const path = require('node:path');
const url = require('node:url');
const { describe, it } = require('node:test');

const {
  detectCjkLanguage,
  detectTextDirection,
  formatBytes,
  getBaseName,
  getExtension,
  normalizePageRange,
  toFileUrl,
  truncateGraphemes
} = require('../../ui/format');

describe('toFileUrl', () => {
  it('encodes POSIX paths so URL syntax characters stay part of the name', () => {
    for (const filePath of ['/tmp/a#b.png', '/tmp/a?b.png', '/tmp/50%41.png', '/Users/me/My Scans/über straße.jpg', '/tmp/a\\b.png', '/tmp/日本語 ファイル.png']) {
      const href = toFileUrl(filePath);
      assert.equal(decodeURIComponent(new URL(href).pathname), filePath, href);
      assert.equal(new URL(href).hash, '');
      assert.equal(new URL(href).search, '');
    }
    assert.equal(toFileUrl('/tmp/50%41.png'), 'file:///tmp/50%2541.png');
  });

  it('turns Windows drive and UNC paths into file URLs', () => {
    assert.equal(toFileUrl('C:\\Users\\me\\a#b.png'), 'file:///C:/Users/me/a%23b.png');
    assert.equal(toFileUrl('d:/scans/50%41.png'), 'file:///D:/scans/50%2541.png');
    assert.equal(toFileUrl('\\\\server\\share\\dir\\a b.png'), 'file://server/share/dir/a%20b.png');
    assert.equal(toFileUrl('\\\\?\\C:\\long\\path.png'), 'file:///C:/long/path.png');
    assert.equal(toFileUrl('\\\\?\\UNC\\server\\share\\x.png'), 'file://server/share/x.png');
  });

  it('matches Node for absolute paths of the host platform', () => {
    const filePath = path.resolve('a#b?c%41 d.png');
    assert.equal(url.fileURLToPath(toFileUrl(filePath)), filePath);
  });

  it('refuses relative and invalid paths', () => {
    for (const value of ['a.png', './a.png', '', null, undefined, 42, '/tmp/a\0b.png']) {
      assert.equal(toFileUrl(value), null);
    }
  });
});

describe('truncateGraphemes', () => {
  it('never splits emoji, surrogate pairs or combining sequences', () => {
    const family = '👨‍👩‍👧';
    assert.equal(truncateGraphemes(`${family}${family}${family}`, 2), `${family}${family}…`);
    assert.equal(truncateGraphemes('e\u0301e\u0301e\u0301', 1, '...'), 'e\u0301...');
    assert.equal(truncateGraphemes('𠮷野家', 1), '𠮷…');
    assert.ok(!truncateGraphemes('😀😀😀', 1).includes('\ufffd'));
  });

  it('returns short text unchanged', () => {
    assert.equal(truncateGraphemes('short', 30), 'short');
    assert.equal(truncateGraphemes(null, 3), '');
  });
});

describe('normalizePageRange', () => {
  it('accepts full-width and IME input', () => {
    assert.deepEqual(normalizePageRange('１－３，５'), { value: '1-3,5', error: null });
    assert.deepEqual(normalizePageRange('１〜３、５'), { value: '1-3,5', error: null });
    assert.deepEqual(normalizePageRange('２～４'), { value: '2-4', error: null });
    assert.deepEqual(normalizePageRange(' 1 - 3 , 5 '), { value: '1-3,5', error: null });
    assert.deepEqual(normalizePageRange('3-, -2'), { value: '3-,-2', error: null });
  });

  it('treats an empty range as all pages', () => {
    for (const value of ['', '   ', null, undefined, ',,']) {
      assert.deepEqual(normalizePageRange(value), { value: '', error: null });
    }
  });

  it('rejects what the backend rejects', () => {
    for (const value of ['abc', '1-2-3', '0', '0-2', '5-3', '-', '1.5', '1;2']) {
      const result = normalizePageRange(value);
      assert.ok(result.error, value);
    }
  });
});

describe('detectCjkLanguage', () => {
  it('detects Japanese from kana, Korean from Hangul and Chinese from Han only', () => {
    assert.equal(detectCjkLanguage('東京都の地図です'), 'ja');
    assert.equal(detectCjkLanguage('ｶﾀｶﾅ'), 'ja');
    assert.equal(detectCjkLanguage('서울특별시'), 'ko');
    assert.equal(detectCjkLanguage('北京市地图'), 'zh');
    assert.equal(detectCjkLanguage('Invoice مرحبا'), '');
    assert.equal(detectCjkLanguage(null), '');
  });
});

describe('formatBytes and path helpers', () => {
  it('formats sizes', () => {
    assert.equal(formatBytes(0), '0 B');
    assert.equal(formatBytes(1536), '1.5 KB');
    assert.equal(formatBytes(-1), 'Unknown');
    assert.equal(formatBytes('x'), 'Unknown');
  });

  it('splits POSIX and Windows paths and handles dotfiles', () => {
    assert.equal(getBaseName('/a/b/c.PNG'), 'c.PNG');
    assert.equal(getBaseName('C:\\a\\b.pdf'), 'b.pdf');
    assert.equal(getExtension('C:\\a\\b.PDF'), '.pdf');
    assert.equal(getExtension('/a/.env'), '');
    assert.equal(getExtension('/a/noext'), '');
  });
});

describe('detectTextDirection', () => {
  it('follows the first letter, skipping digits and punctuation', () => {
    assert.equal(detectTextDirection('مرحبا Hello'), 'rtl');
    assert.equal(detectTextDirection('  42. שלום world'), 'rtl');
    assert.equal(detectTextDirection('Total: مرحبا'), 'ltr');
    assert.equal(detectTextDirection('東京 مرحبا'), 'ltr');
  });

  it('is empty without letters', () => {
    assert.equal(detectTextDirection('123 - 456'), '');
    assert.equal(detectTextDirection(''), '');
    assert.equal(detectTextDirection(null), '');
  });
});
