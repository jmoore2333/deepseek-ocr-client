'use strict';

const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const test = require('node:test');

const {
  buildUvSetupEnv,
  classifySetupFailure,
  createUvProgressParser,
  getUvLinkMode,
  proxyUrlFromPacResult,
  stripAnsi,
  uvGlobalArgs
} = require('../../lib/uv-env');

const DIRS = { uvCacheDir: '/data/python_env/uv-cache', pipCacheDir: '/data/python_env/pip-cache', pythonInstallDir: '/data/python_env/python' };

test('buildUvSetupEnv strips user uv configuration but keeps proxy and CA settings', () => {
  const env = buildUvSetupEnv({
    ...DIRS,
    baseEnv: {
      PATH: '/usr/bin',
      HOME: '/Users/someone',
      UV_CONFIG_FILE: '/Users/someone/uv.toml',
      UV_LINK_MODE: 'symlink',
      UV_INDEX_URL: 'https://evil.example/simple',
      UV_EXTRA_INDEX_URL: 'https://extra.example/simple',
      UV_OFFLINE: '1',
      UV_PYTHON_PREFERENCE: 'only-system',
      UV_PYTHON_INSTALL_DIR: '/Users/someone/.pythons',
      uv_native_tls: 'false',
      UV_HTTP_TIMEOUT: '600',
      UV_CONCURRENT_DOWNLOADS: '2',
      HTTPS_PROXY: 'http://proxy.corp:3128',
      http_proxy: 'http://proxy.corp:3128',
      NO_PROXY: 'localhost,.corp',
      SSL_CERT_FILE: '/etc/corp-ca.pem',
      SSL_CERT_DIR: '/etc/ssl/certs',
      REQUESTS_CA_BUNDLE: '/etc/corp-ca.pem',
      PYTHONPATH: '/somewhere',
      PYTHONHOME: '/elsewhere',
      VIRTUAL_ENV: '/Users/someone/venv',
      TRANSFORMERS_CACHE: '/Users/someone/.cache/hf'
    }
  });
  for (const removed of ['UV_CONFIG_FILE', 'UV_LINK_MODE', 'UV_INDEX_URL', 'UV_EXTRA_INDEX_URL', 'UV_OFFLINE',
    'UV_PYTHON_PREFERENCE', 'uv_native_tls', 'PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'TRANSFORMERS_CACHE']) {
    assert.equal(env[removed], undefined, removed);
  }
  assert.equal(env.UV_NO_CONFIG, '1');
  assert.equal(env.UV_CACHE_DIR, DIRS.uvCacheDir);
  assert.equal(env.UV_PYTHON_INSTALL_DIR, DIRS.pythonInstallDir);
  assert.equal(env.UV_PYTHON_INSTALL_BIN, '0');
  assert.equal(env.UV_PYTHON_INSTALL_REGISTRY, '0');
  assert.equal(env.UV_PYTHON_DOWNLOADS, 'manual');
  assert.equal(env.UV_SYSTEM_CERTS, '1');
  assert.equal(env.PIP_CACHE_DIR, DIRS.pipCacheDir);
  // Allowlisted tuning knobs survive, user values win over the default timeout.
  assert.equal(env.UV_HTTP_TIMEOUT, '600');
  assert.equal(env.UV_CONCURRENT_DOWNLOADS, '2');
  for (const kept of ['HTTPS_PROXY', 'http_proxy', 'NO_PROXY', 'SSL_CERT_FILE', 'SSL_CERT_DIR', 'REQUESTS_CA_BUNDLE', 'PATH', 'HOME']) {
    assert.ok(env[kept], kept);
  }
  const uvKeys = Object.keys(env).filter((key) => key.toUpperCase().startsWith('UV_')).sort();
  assert.deepEqual(uvKeys, [
    'UV_CACHE_DIR', 'UV_CONCURRENT_DOWNLOADS', 'UV_HTTP_TIMEOUT', 'UV_NO_CONFIG', 'UV_NO_PROGRESS',
    'UV_PYTHON_DOWNLOADS', 'UV_PYTHON_INSTALL_BIN', 'UV_PYTHON_INSTALL_DIR', 'UV_PYTHON_INSTALL_REGISTRY', 'UV_SYSTEM_CERTS'
  ]);
});

test('buildUvSetupEnv adds the system proxy only when no proxy variable is set', () => {
  const withSystem = buildUvSetupEnv({ ...DIRS, baseEnv: { PATH: '/bin' }, systemProxyUrl: 'http://proxy.corp:8080' });
  assert.equal(withSystem.HTTPS_PROXY, 'http://proxy.corp:8080');
  assert.equal(withSystem.HTTP_PROXY, 'http://proxy.corp:8080');
  assert.equal(buildUvSetupEnv({ ...DIRS, baseEnv: { PATH: '/bin' } }).HTTPS_PROXY, undefined);
  const explicit = buildUvSetupEnv({ ...DIRS, baseEnv: { https_proxy: 'http://mine:1' }, systemProxyUrl: 'http://proxy.corp:8080' });
  assert.equal(explicit.HTTPS_PROXY, undefined);
  assert.equal(explicit.https_proxy, 'http://mine:1');
});

test('buildUvSetupEnv replaces differently cased duplicates (Windows env is case-insensitive)', () => {
  const env = buildUvSetupEnv({ ...DIRS, baseEnv: { Pip_Cache_Dir: 'C:\\elsewhere', PythonUtf8: '0' } });
  assert.equal(env.Pip_Cache_Dir, undefined);
  assert.equal(env.PythonUtf8, undefined);
  assert.equal(env.PIP_CACHE_DIR, DIRS.pipCacheDir);
  assert.equal(env.PYTHONUTF8, '1');
});

test('proxyUrlFromPacResult converts Chromium proxy rules', () => {
  assert.equal(proxyUrlFromPacResult('DIRECT'), null);
  assert.equal(proxyUrlFromPacResult(''), null);
  assert.equal(proxyUrlFromPacResult('PROXY proxy.corp:3128; DIRECT'), 'http://proxy.corp:3128');
  assert.equal(proxyUrlFromPacResult('HTTPS secure.corp:443'), 'https://secure.corp:443');
  assert.equal(proxyUrlFromPacResult('SOCKS5 socks.corp:1080'), 'socks5://socks.corp:1080');
  assert.equal(proxyUrlFromPacResult('QUIC odd:1; PROXY p:1'), 'http://p:1');
  assert.equal(proxyUrlFromPacResult('DIRECT; PROXY p:1'), null);
});

test('getUvLinkMode never symlinks into the cache', () => {
  assert.equal(getUvLinkMode('darwin'), 'clone');
  assert.equal(getUvLinkMode('linux'), 'hardlink');
  assert.equal(getUvLinkMode('win32'), 'hardlink');
});

test('classifySetupFailure turns uv and Python errors into codes and hints', () => {
  const cases = [
    ['ImportError: DLL load failed while importing _C: The specified module could not be found. Error loading "c10.dll"', 'vcredist_missing'],
    ['OSError: [WinError 126] The specified module could not be found', 'vcredist_missing'],
    ['error: Failed to write to the file: No space left on device (os error 28)', 'insufficient_disk_space'],
    ['error: There is not enough space on the disk. (os error 112)', 'insufficient_disk_space'],
    ['error: Request failed after 3 retries\n  Caused by: invalid peer certificate: UnknownIssuer', 'tls_error'],
    ['error: Hash mismatch for `torch==2.6.0+cu124`', 'hash_mismatch'],
    ['error: Failed to fetch: `https://pypi.org/simple/flask/`\n  Caused by: dns error: failed to lookup address', 'network_error'],
    ['error: Request failed: 407 Proxy Authentication Required', 'network_error'],
    ['Traceback: KeyError: something else', null]
  ];
  for (const [text, code] of cases) {
    const result = classifySetupFailure(text);
    assert.equal(result.code, code, text);
    assert.equal(Boolean(result.hint), code !== null, text);
    // The window has no Retry button: the hint names the one that starts setup again.
    if (result.hint && code !== 'vcredist_missing') {
      assert.match(result.hint, /Restart OCR engine/, text);
      assert.doesNotMatch(result.hint, /\bretry\b/i, text);
    }
  }
});

test('setup hints never point at a Retry button', () => {
  for (const file of ['lib/uv-env.js', 'lib/runtime-setup.js']) {
    const source = fs.readFileSync(path.join(__dirname, '..', '..', file), 'utf8');
    const hints = source.match(/hint:?\s*[^;]*?['`][^'`]*\bretry\b[^'`]*['`]/gi) || [];
    assert.deepEqual(hints, [], file);
  }
});

test('createUvProgressParser turns uv output into status messages with a rising fraction', () => {
  const updates = [];
  const parser = createUvProgressParser((update) => updates.push(update));
  [
    'Using Python 3.11.18 environment at: /x/venv',
    'Resolved 82 packages in 171ms',
    'Downloading scipy (19.4MiB)',
    'Downloading mlx-metal (53.2MiB)',
    ' Downloaded scipy',
    ' Downloaded mlx-metal',
    'Prepared 82 packages in 7.1s',
    'Installed 82 packages in 412ms',
    ' + flask==3.1.3'
  ].forEach((line) => parser.push(line));
  assert.deepEqual(updates.map((update) => update.message), [
    'Resolved 82 packages',
    'Downloading scipy (19.4MiB)...',
    'Downloading mlx-metal (53.2MiB)...',
    'Downloaded scipy (1 of 2 large packages)',
    'Downloaded mlx-metal (2 of 2 large packages)',
    'Installing 82 packages...',
    'Installed 82 packages'
  ]);
  const fractions = updates.map((update) => update.fraction);
  assert.ok(fractions.every((value, index) => index === 0 || value >= fractions[index - 1]), `rising: ${fractions}`);
  assert.ok(fractions.every((value) => value >= 0 && value <= 1));
  const noop = [];
  createUvProgressParser((update) => noop.push(update)).push('Audited 82 packages in 3ms');
  assert.deepEqual(noop, [{ message: 'All 82 packages are up to date', fraction: 1 }]);
});

test('createUvProgressParser never moves backwards when a download starts after another finished', () => {
  const fractions = [];
  const parser = createUvProgressParser((update) => fractions.push(update.fraction));
  // done/started goes 0/1 -> 1/1 -> 1/2 -> 2/2: without the guard the bar
  // would jump from 85% back to 47%.
  ['Downloading small (1.0MiB)', ' Downloaded small', 'Downloading torch (2.3GiB)', ' Downloaded torch',
    'Prepared 2 packages in 9s', 'Installed 2 packages in 1s'].forEach((line) => parser.push(line));
  assert.equal(fractions.length, 6);
  assert.ok(fractions.every((value, index) => index === 0 || value >= fractions[index - 1]), `monotonic: ${fractions}`);
});

test('coloured uv output (FORCE_COLOR / CLICOLOR_FORCE) is parsed and classified like plain output', () => {
  // Lines as uv 0.13.13 prints them with CLICOLOR_FORCE=1 into a pipe.
  const coloured = [
    '\u001b[2mResolved \u001b[1m82 packages\u001b[0m \u001b[2min 93ms\u001b[0m\u001b[0m',
    '\u001b[36m\u001b[1mDownloading\u001b[0m\u001b[39m torch \u001b[2m(2.3GiB)\u001b[0m',
    ' \u001b[32m\u001b[1mDownloaded\u001b[0m\u001b[39m torch',
    '\u001b[2mInstalled \u001b[1m82 packages\u001b[0m \u001b[2min 1.2s\u001b[0m\u001b[0m'
  ];
  const messages = [];
  const parser = createUvProgressParser((update) => messages.push(update.message));
  coloured.forEach((line) => parser.push(line));
  assert.deepEqual(messages, [
    'Resolved 82 packages',
    'Downloading torch (2.3GiB)...',
    'Downloaded torch (1 of 1 large packages)',
    'Installed 82 packages'
  ]);
  assert.equal(stripAnsi(coloured[0]), 'Resolved 82 packages in 93ms');
  assert.equal(stripAnsi('\u001b]8;;https://x\u0007link\u001b]8;;\u0007'), 'link');
  const failure = classifySetupFailure('\u001b[31m\u001b[1merror\u001b[0m: Failed to \u001b[1mfetch\u001b[0m: dns error');
  assert.equal(failure.code, 'network_error');
});

test('uvGlobalArgs ignores the user configuration and turns colours off', () => {
  assert.deepEqual(uvGlobalArgs(), ['--no-config', '--color', 'never']);
});
