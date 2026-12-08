'use strict';

const assert = require('node:assert/strict');
const { describe, it } = require('node:test');

const {
  ALLOWED_PERMISSIONS,
  CONTENT_SECURITY_POLICY,
  classifyFileRequest,
  fileUrlToLocalPath,
  isAppEntryUrl,
  isDevToolsUrl,
  isKeyInside,
  isPermissionAllowed,
  isTrustedExternalUrl,
  normalizePathKey,
  toSafeExternalUrl
} = require('../../lib/window-security');

const POSIX_ROOT = '/Applications/DeepSeek.app/Contents/Resources/app.asar';
const WIN_ROOT = 'C:\\Program Files\\DeepSeek\\resources\\app.asar';

describe('toSafeExternalUrl', () => {
  it('accepts plain https URLs', () => {
    assert.equal(toSafeExternalUrl('https://example.com/docs?q=1#part'), 'https://example.com/docs?q=1#part');
    assert.equal(toSafeExternalUrl('https://huggingface.co/deepseek-ai'), 'https://huggingface.co/deepseek-ai');
    assert.equal(toSafeExternalUrl('HTTPS://Example.COM/'), 'https://example.com/');
  });

  it('refuses every other scheme', () => {
    for (const url of [
      'http://example.com/',
      'smb://server/share',
      'file:///etc/hosts',
      'file://server/share/x.exe',
      'javascript:alert(1)',
      'data:text/html,<b>x</b>',
      'mailto:someone@example.com',
      'ms-msdt:/id',
      'vscode://file/x',
      'ftp://example.com/'
    ]) {
      assert.equal(toSafeExternalUrl(url), null, url);
    }
  });

  it('refuses user names and passwords, which disguise the real host', () => {
    assert.equal(toSafeExternalUrl('https://github.com@example.invalid/'), null);
    assert.equal(toSafeExternalUrl('https://user:secret@example.com/'), null);
    assert.equal(toSafeExternalUrl('https://:secret@example.com/'), null);
  });

  it('refuses control characters, whitespace, junk and very long URLs', () => {
    assert.equal(toSafeExternalUrl('https://exa\nmple.com/'), null);
    assert.equal(toSafeExternalUrl('https://example.com/\t'), null);
    assert.equal(toSafeExternalUrl(' https://example.com/'), null);
    assert.equal(toSafeExternalUrl('https://example.com/a b'), null);
    assert.equal(toSafeExternalUrl('not a url'), null);
    assert.equal(toSafeExternalUrl(''), null);
    assert.equal(toSafeExternalUrl(null), null);
    assert.equal(toSafeExternalUrl({ href: 'https://example.com/' }), null);
    assert.equal(toSafeExternalUrl(`https://example.com/${'a'.repeat(2048)}`), null);
  });
});

describe('isTrustedExternalUrl', () => {
  it('trusts the project sites and their subdomains only', () => {
    assert.equal(isTrustedExternalUrl('https://github.com/jmoore2333/deepseek-ocr-client'), true);
    assert.equal(isTrustedExternalUrl('https://docs.github.com/'), true);
    assert.equal(isTrustedExternalUrl('https://huggingface.co/deepseek-ai/DeepSeek-OCR-2'), true);
    assert.equal(isTrustedExternalUrl('https://github.com.example.invalid/'), false);
    assert.equal(isTrustedExternalUrl('https://evilgithub.com/'), false);
    assert.equal(isTrustedExternalUrl('https://example.com/?u=https://github.com'), false);
    assert.equal(isTrustedExternalUrl('not a url'), false);
  });
});

describe('normalizePathKey', () => {
  it('resolves POSIX paths and keeps their case', () => {
    assert.equal(normalizePathKey('/Users/a/../b/./Scan.PNG', 'darwin'), '/Users/b/Scan.PNG');
    assert.equal(normalizePathKey('/tmp//x.png', 'linux'), '/tmp/x.png');
  });

  it('folds case and separators on Windows', () => {
    assert.equal(normalizePathKey('C:/Users/A/Scan.PNG', 'win32'), 'c:\\users\\a\\scan.png');
    assert.equal(normalizePathKey('c:\\users\\a\\..\\b\\x.pdf', 'win32'), 'c:\\users\\b\\x.pdf');
    assert.equal(normalizePathKey('\\\\server\\share\\x.png', 'win32'), '\\\\server\\share\\x.png');
  });

  it('refuses relative, drive-less, empty and NUL paths', () => {
    assert.equal(normalizePathKey('scan.png', 'darwin'), null);
    assert.equal(normalizePathKey('./scan.png', 'linux'), null);
    assert.equal(normalizePathKey('\\Users\\a\\x.png', 'win32'), null);
    assert.equal(normalizePathKey('C:x.png', 'win32'), null);
    assert.equal(normalizePathKey('', 'darwin'), null);
    assert.equal(normalizePathKey('/tmp/a\0b.png', 'darwin'), null);
    assert.equal(normalizePathKey(42, 'darwin'), null);
  });
});

describe('isKeyInside', () => {
  it('compares whole path segments', () => {
    assert.equal(isKeyInside('/data/outputs/queue_1', '/data/outputs', 'darwin'), true);
    assert.equal(isKeyInside('/data/outputs', '/data/outputs', 'darwin'), true);
    assert.equal(isKeyInside('/data/outputs-old/queue_1', '/data/outputs', 'darwin'), false);
    assert.equal(isKeyInside('/data', '/data/outputs', 'darwin'), false);
    assert.equal(isKeyInside('c:\\data\\outputs\\q', 'c:\\data\\outputs', 'win32'), true);
    assert.equal(isKeyInside('d:\\data\\outputs\\q', 'c:\\data\\outputs', 'win32'), false);
    assert.equal(isKeyInside(null, '/data', 'darwin'), false);
  });
});

describe('fileUrlToLocalPath', () => {
  it('decodes local file URLs per platform', () => {
    assert.equal(fileUrlToLocalPath('file:///Users/a/My%20Scan%23.png', 'darwin'), '/Users/a/My Scan#.png');
    assert.equal(fileUrlToLocalPath('file:///C:/Users/a/x.png', 'win32'), 'C:\\Users\\a\\x.png');
    assert.equal(fileUrlToLocalPath('file://server/share/x.png', 'win32'), '\\\\server\\share\\x.png');
  });

  it('refuses other schemes, remote hosts on POSIX and encoded separators', () => {
    assert.equal(fileUrlToLocalPath('https://example.com/x.png', 'darwin'), null);
    assert.equal(fileUrlToLocalPath('file://server/share/x.png', 'darwin'), null);
    assert.equal(fileUrlToLocalPath('file:///Users/a%2F..%2Fb/x.png', 'darwin'), null);
    assert.equal(fileUrlToLocalPath('file:///C:/a%5C..%5Cb/x.png', 'win32'), null);
    assert.equal(fileUrlToLocalPath('::', 'darwin'), null);
  });
});

describe('isAppEntryUrl', () => {
  it('matches the app document, with or without a fragment', () => {
    assert.equal(isAppEntryUrl(`file://${POSIX_ROOT}/index.html`, POSIX_ROOT, 'darwin'), true);
    assert.equal(isAppEntryUrl(`file://${POSIX_ROOT}/index.html#queue`, POSIX_ROOT, 'darwin'), true);
    assert.equal(isAppEntryUrl('file:///c:/program%20files/deepseek/resources/APP.ASAR/Index.html', WIN_ROOT, 'win32'), true);
  });

  it('refuses anything else', () => {
    assert.equal(isAppEntryUrl(`file://${POSIX_ROOT}/index.html?x=1`, POSIX_ROOT, 'darwin'), false);
    assert.equal(isAppEntryUrl(`file://${POSIX_ROOT}/other.html`, POSIX_ROOT, 'darwin'), false);
    assert.equal(isAppEntryUrl('file:///tmp/index.html', POSIX_ROOT, 'darwin'), false);
    assert.equal(isAppEntryUrl(`file://host${POSIX_ROOT}/index.html`, POSIX_ROOT, 'darwin'), false);
    assert.equal(isAppEntryUrl('about:srcdoc', POSIX_ROOT, 'darwin'), false);
    assert.equal(isAppEntryUrl('about:blank', POSIX_ROOT, 'darwin'), false);
    assert.equal(isAppEntryUrl('https://example.com/index.html', POSIX_ROOT, 'darwin'), false);
    assert.equal(isAppEntryUrl(`file://${POSIX_ROOT.toUpperCase()}/INDEX.HTML`, POSIX_ROOT, 'darwin'), false);
    assert.equal(isAppEntryUrl('', POSIX_ROOT, 'darwin'), false);
  });
});

describe('classifyFileRequest', () => {
  const url = (relative) => `file://${POSIX_ROOT}/${relative}`;

  it('serves the app UI files', () => {
    assert.deepEqual(classifyFileRequest(url('index.html'), POSIX_ROOT, 'darwin'), {
      kind: 'app',
      filePath: `${POSIX_ROOT}/index.html`,
      isDocument: true
    });
    for (const relative of ['renderer.js', 'styles.css', 'vendor/purify.min.js', 'ui/errors.js', 'assets/icons/icon.png']) {
      const target = classifyFileRequest(url(relative), POSIX_ROOT, 'darwin');
      assert.equal(target.kind, 'app', relative);
      assert.equal(target.isDocument, false, relative);
    }
  });

  it('treats the rest of the app directory like any other local file', () => {
    for (const relative of ['main.js', 'preload.js', 'package.json', 'lib/ipc-guard.js', 'node_modules/x/index.js',
      'tests/e2e/mock_backend.js', 'vendor', 'vendor/../main.js', 'vendor%2F..%2Fmain.js', 'INDEX.html']) {
      const target = classifyFileRequest(url(relative), POSIX_ROOT, 'darwin');
      assert.notEqual(target && target.kind, 'app', relative);
    }
    assert.deepEqual(classifyFileRequest('file:///Users/a/scan.png', POSIX_ROOT, 'darwin'), {
      kind: 'local',
      filePath: '/Users/a/scan.png'
    });
  });

  it('is case-insensitive on Windows', () => {
    const target = classifyFileRequest('file:///C:/Program%20Files/DeepSeek/resources/app.asar/VENDOR/marked.min.js', WIN_ROOT, 'win32');
    assert.equal(target.kind, 'app');
    assert.equal(classifyFileRequest('file:///C:/Program%20Files/DeepSeek/resources/app.asar/Main.js', WIN_ROOT, 'win32').kind, 'local');
  });

  it('refuses URLs that name no local file', () => {
    assert.equal(classifyFileRequest('file://evil.example/share/x.js', POSIX_ROOT, 'darwin'), null);
    assert.equal(classifyFileRequest('https://example.com/x.js', POSIX_ROOT, 'darwin'), null);
  });
});

describe('CONTENT_SECURITY_POLICY', () => {
  const directives = Object.fromEntries(CONTENT_SECURITY_POLICY.split(';').map((part) => {
    const [name, ...values] = part.trim().split(/\s+/);
    return [name, values];
  }));

  it('denies by default and allows only what the app uses', () => {
    assert.deepEqual(directives['default-src'], ["'none'"]);
    assert.deepEqual(directives['script-src'], ["'self'"]);
    assert.deepEqual(directives['style-src'], ["'self'", "'unsafe-inline'"]);
    assert.deepEqual(directives['img-src'], ["'self'", 'data:', 'blob:', 'ocr-backend:']);
    for (const name of ['connect-src', 'object-src', 'frame-src', 'worker-src', 'base-uri', 'form-action', 'frame-ancestors']) {
      assert.deepEqual(directives[name], ["'none'"], name);
    }
    assert.doesNotMatch(CONTENT_SECURITY_POLICY, /unsafe-eval|http:|https:|\*/);
  });
});

describe('isPermissionAllowed', () => {
  const appUrl = `file://${POSIX_ROOT}/index.html`;

  it('grants clipboard writes to the app document only', () => {
    assert.deepEqual([...ALLOWED_PERMISSIONS], ['clipboard-sanitized-write']);
    assert.equal(isPermissionAllowed({ permission: 'clipboard-sanitized-write', requestingUrl: appUrl, appRoot: POSIX_ROOT, platform: 'darwin' }), true);
    assert.equal(isPermissionAllowed({ permission: 'clipboard-sanitized-write', requestingUrl: 'https://example.com/', appRoot: POSIX_ROOT, platform: 'darwin' }), false);
    assert.equal(isPermissionAllowed({ permission: 'clipboard-sanitized-write', requestingUrl: undefined, appRoot: POSIX_ROOT, platform: 'darwin' }), false);
  });

  it('denies everything else, even to the app document', () => {
    for (const permission of ['clipboard-read', 'media', 'geolocation', 'notifications', 'openExternal', 'fullscreen', 'hid', 'usb', 'serial', 'unknown']) {
      assert.equal(isPermissionAllowed({ permission, requestingUrl: appUrl, appRoot: POSIX_ROOT, platform: 'darwin' }), false, permission);
    }
  });
});

describe('isDevToolsUrl', () => {
  it('recognizes DevTools pages only', () => {
    assert.equal(isDevToolsUrl('devtools://devtools/bundled/devtools_app.html'), true);
    assert.equal(isDevToolsUrl('file:///devtools/x.html'), false);
    assert.equal(isDevToolsUrl(undefined), false);
  });
});
