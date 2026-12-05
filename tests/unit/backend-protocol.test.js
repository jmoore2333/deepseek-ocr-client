'use strict';

const assert = require('node:assert/strict');
const { describe, it } = require('node:test');

const {
  BACKEND_PROTOCOL_HOST,
  BACKEND_PROTOCOL_PRIVILEGES,
  BACKEND_PROTOCOL_SCHEME,
  resolveBackendProtocolPath
} = require('../../lib/backend-protocol');

describe('ocr-backend scheme', () => {
  it('is registered with the contract privileges', () => {
    assert.equal(BACKEND_PROTOCOL_SCHEME, 'ocr-backend');
    assert.equal(BACKEND_PROTOCOL_HOST, 'local');
    assert.deepEqual({ ...BACKEND_PROTOCOL_PRIVILEGES }, {
      standard: true,
      secure: true,
      supportFetchAPI: true,
      stream: true
    });
    assert.ok(Object.isFrozen(BACKEND_PROTOCOL_PRIVILEGES));
  });
});

describe('resolveBackendProtocolPath', () => {
  it('allows the current page image', () => {
    assert.equal(resolveBackendProtocolPath('ocr-backend://local/current_page_image'), '/current_page_image');
    assert.equal(resolveBackendProtocolPath('ocr-backend://local/current_page_image?t=1712345678901'), '/current_page_image');
  });

  it('allows files below outputs/, re-encoded per segment', () => {
    assert.equal(
      resolveBackendProtocolPath('ocr-backend://local/outputs/images/0.jpg?t=1'),
      '/outputs/images/0.jpg'
    );
    assert.equal(
      resolveBackendProtocolPath('ocr-backend://local/outputs/queue_20260101_000000/file_001_scan/images/figure%201.png'),
      '/outputs/queue_20260101_000000/file_001_scan/images/figure%201.png'
    );
    assert.equal(
      resolveBackendProtocolPath('ocr-backend://local/outputs/images/%C3%BCbersicht%20(1).png'),
      '/outputs/images/%C3%BCbersicht%20(1).png'
    );
    assert.equal(
      resolveBackendProtocolPath('ocr-backend://local/outputs/images/a%2Bb%26c.png'),
      '/outputs/images/a%2Bb%26c.png'
    );
  });

  it('rejects other schemes, hosts, ports and credentials', () => {
    for (const url of [
      'http://local/current_page_image',
      'file:///current_page_image',
      'ocr-backend://elsewhere/current_page_image',
      'ocr-backend://127.0.0.1/current_page_image',
      'ocr-backend://local:5000/current_page_image',
      'ocr-backend://user:pass@local/current_page_image',
      'not a url',
      '',
      null
    ]) {
      assert.equal(resolveBackendProtocolPath(url), null, url);
    }
  });

  it('rejects paths that are not on the allowlist', () => {
    for (const url of [
      'ocr-backend://local/',
      'ocr-backend://local/health',
      'ocr-backend://local/progress',
      'ocr-backend://local/etc/passwd',
      'ocr-backend://local/current_page_image/extra',
      'ocr-backend://local/outputs',
      'ocr-backend://local/outputs/',
      'ocr-backend://local/outputs//images/0.jpg',
      'ocr-backend://local/outputs/images/'
    ]) {
      assert.equal(resolveBackendProtocolPath(url), null, url);
    }
  });

  it('rejects traversal in any spelling', () => {
    for (const url of [
      'ocr-backend://local/../x',
      'ocr-backend://local/outputs/../backend.json',
      'ocr-backend://local/outputs/images/../../x',
      'ocr-backend://local/outputs/%2e%2e/x',
      'ocr-backend://local/outputs/%2E%2E/%2e%2e/x',
      'ocr-backend://local/outputs/images/..%2f..%2fx',
      'ocr-backend://local/outputs/images/..%2F..%2Fx',
      'ocr-backend://local/outputs/images/..%5c..%5cx',
      'ocr-backend://local/outputs/images\\..\\..\\x',
      'ocr-backend://local/outputs/%2fetc%2fpasswd',
      'ocr-backend://local/outputs/C%3a%5cWindows%5cwin.ini',
      'ocr-backend://local/outputs/images/x.png%00.txt',
      'ocr-backend://local/outputs/images/%E0%A4%A'
    ]) {
      assert.equal(resolveBackendProtocolPath(url), null, url);
    }
  });

  it('accepts only a numeric t= cache buster as query', () => {
    for (const url of [
      'ocr-backend://local/current_page_image?t=abc',
      'ocr-backend://local/current_page_image?t=',
      'ocr-backend://local/current_page_image?t=1&t=2',
      'ocr-backend://local/current_page_image?t=1&x=2',
      'ocr-backend://local/current_page_image?url=http://example.invalid/',
      `ocr-backend://local/current_page_image?t=${'1'.repeat(21)}`
    ]) {
      assert.equal(resolveBackendProtocolPath(url), null, url);
    }
  });
});
