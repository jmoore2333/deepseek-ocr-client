'use strict';

const assert = require('node:assert/strict');
const { describe, it } = require('node:test');

const { RESTART_BACKEND, describeError, describeStartupFailure } = require('../../ui/errors');

describe('describeError', () => {
  it('maps transport failures to a restartable engine message and keeps the original text', () => {
    for (const raw of [
      'connect ECONNREFUSED 127.0.0.1:53111',
      'The OCR backend is not running.',
      'Request failed with status code 403',
      'Request failed with status code 401',
      'Request failed with status code 404',
      'socket hang up'
    ]) {
      const described = describeError(raw);
      assert.equal(described.summary, "The OCR engine isn't running. Restart it, then try again.", raw);
      assert.equal(described.details, raw);
      assert.equal(described.action, RESTART_BACKEND);
    }
  });

  it('names the problem for image, PDF, file and resource errors', () => {
    const cases = [
      ["cannot identify image file '/tmp/tmpab12.jpg'", "This image can't be read. It may be damaged or in an unsupported format."],
      ['Failed to render PDF: PDFium: Data format error', "This PDF can't be read. It may be damaged or password-protected."],
      ["ENOENT: no such file or directory, open '/Users/me/scan.png'", 'The file was moved or deleted. Select it again.'],
      ['EACCES: permission denied', "The app isn't allowed to read or write this file (permission denied)."],
      ['ENOSPC: no space left on device', 'The disk is full. Free up some space, then try again.'],
      ['CUDA error: out of memory', 'The GPU or computer ran out of memory. Try a smaller page or Size setting, or close other apps.'],
      ['timeout of 2000ms exceeded', 'The OCR engine did not answer in time. Try again; if it keeps happening, restart the engine.'],
      ['Request failed with status code 500', 'The OCR engine reported an internal error. Export Diagnostics has the details.']
    ];
    for (const [raw, summary] of cases) {
      const described = describeError(new Error(raw));
      assert.equal(described.summary, summary, raw);
      assert.equal(described.details, raw);
    }
  });

  it('shows readable messages as they are, first line only, without details when nothing is hidden', () => {
    assert.deepEqual(describeError('Page 9 is out of range (1-3)'), {
      summary: 'Page 9 is out of range (1-3)',
      details: '',
      action: null
    });
    const described = describeError('Model failed\nTraceback (most recent call last):\n  File "x.py"');
    assert.equal(described.summary, 'Model failed');
    assert.match(described.details, /Traceback/);
    assert.equal(describeError('x'.repeat(500)).summary.length, 201);
  });

  it('keeps markup as plain text and handles empty input', () => {
    assert.equal(describeError('<img src=x onerror=alert(1)> failed').summary, '<img src=x onerror=alert(1)> failed');
    assert.deepEqual(describeError(null), { summary: 'Something went wrong.', details: '', action: null });
    assert.deepEqual(describeError(''), { summary: 'Something went wrong.', details: '', action: null });
  });
});

describe('describeStartupFailure', () => {
  it('keeps short single-line messages as they are', () => {
    const message = "Startup failed: The OCR backend could not load its Python packages: ModuleNotFoundError: No module named 'flask'";
    assert.deepEqual(describeStartupFailure(message), {
      summary: "The OCR backend could not load its Python packages: ModuleNotFoundError: No module named 'flask'",
      details: ''
    });
  });

  it('summarizes long setup logs in one line and keeps the log as details', () => {
    const log = [
      'Command failed: /app/runtime/uv pip install --python /venv/bin/python torch>=2.6.0 torchvision>=0.21.0',
      'error: Failed to download `torch==2.6.0`',
      '  Caused by: request or response body error: operation timed out',
      'x'.repeat(3000)
    ].join('\n');
    const described = describeStartupFailure(`Startup failed: ${log}`);
    assert.equal(described.summary, "Couldn't download PyTorch (timed out). Check your internet connection or proxy, then restart the OCR engine.");
    assert.equal(described.details, log);

    const network = describeStartupFailure(`uv pip install failed\nerror: Failed to fetch: https://pypi.org/simple/flask/\n  Caused by: dns error\n${'y'.repeat(400)}`);
    assert.match(network.summary, /required Python packages/);

    const disk = describeStartupFailure(`Setup failed\nOSError: [Errno 28] No space left on device\n${'z'.repeat(400)}`);
    assert.match(disk.summary, /disk space/);

    const unknown = describeStartupFailure(`Something odd happened while preparing\n${'w'.repeat(400)}`);
    assert.equal(unknown.summary, 'Something odd happened while preparing');
  });

  // main.js runCommand: `Command failed (${code}): ${command} ${args}\n${stderr}`.
  const UV = '/Users/me/Library/Application Support/deepseek-ocr-client/ocr-data/python_env/uv/uv';
  const PY = '/Users/me/Library/Application Support/deepseek-ocr-client/ocr-data/python_env/venv/bin/python';

  it('never shows a failed setup command line as the summary', () => {
    const cases = [
      `Startup failed: Command failed (1): ${UV} pip install --python ${PY} -r /app/requirements.txt\n  × Something uv did not expect\n  ╰─▶ details`,
      `Startup failed: Command failed (2): ${UV} pip install --python ${PY} flask`,
      `Startup failed: Command failed to start: ${UV} pip install --python ${PY} flask (spawn EACCES)`,
      'Startup failed: Could not locate standalone Python under /app/python',
      'Startup failed: Python install directory not found: /app/python'
    ];
    for (const message of cases) {
      const described = describeStartupFailure(message);
      assert.equal(
        described.summary,
        "Setup couldn't finish preparing the OCR engine's Python environment. Open Details or export diagnostics, then restart the OCR engine.",
        message
      );
      assert.equal(described.details, message.replace(/^Startup failed: /, ''));
      assert.doesNotMatch(described.summary, /\//);
    }
  });

  it('names hash mismatches, unsolvable requirements and certificate errors', () => {
    const hash = describeStartupFailure([
      `Startup failed: Command failed (2): ${UV} pip sync --require-hashes /app/locks/macos-arm64.txt`,
      'error: Failed to download `torch==2.6.0`',
      '  Caused by: Hash mismatch for `torch==2.6.0`',
      '',
      'Expected:',
      '  sha256:aaaa',
      '',
      'Computed:',
      '  sha256:bbbb'
    ].join('\n'));
    assert.match(hash.summary, /failed its integrity check/);
    assert.match(hash.details, /Hash mismatch/);

    const pipHash = describeStartupFailure(`Command failed (1): ${PY} -m pip install\nERROR: THESE PACKAGES DO NOT MATCH THE HASHES FROM THE REQUIREMENTS FILE.`);
    assert.match(pipHash.summary, /failed its integrity check/);

    const unsolvable = describeStartupFailure([
      `Startup failed: Command failed (1): ${UV} pip install --python ${PY} -r /app/requirements.txt`,
      '  × No solution found when resolving dependencies:',
      '  ╰─▶ Because only torch<2.4 is available and you require torch>=2.6.0, we can conclude that your requirements are unsatisfiable.'
    ].join('\n'));
    assert.match(unsolvable.summary, /couldn't find versions/);

    const certificate = describeStartupFailure([
      `Startup failed: Command failed (2): ${UV} pip install --python ${PY} flask`,
      'error: Failed to fetch: `https://pypi.org/simple/flask/`',
      '  Caused by: Request failed after 3 retries',
      '  Caused by: error sending request for url (https://pypi.org/simple/flask/)',
      '  Caused by: client error (Connect)',
      '  Caused by: invalid peer certificate: UnknownIssuer'
    ].join('\n'));
    assert.match(certificate.summary, /certificate problem/);

    const offline = describeStartupFailure([
      `Startup failed: Command failed (2): ${UV} pip install --python ${PY} flask`,
      'error: Failed to fetch: `https://pypi.org/simple/flask/`',
      '  Caused by: dns error: failed to lookup address information'
    ].join('\n'));
    assert.match(offline.summary, /required Python packages\. Check your internet connection/);
  });

  it('keeps short backend messages that are not setup steps as they are', () => {
    for (const message of [
      'The OCR backend exited during startup (exit code 1).',
      'The OCR backend could not listen on a local port (127.0.0.1:0: [Errno 48] Address already in use).',
      'The OCR backend answered with an unexpected instance id.'
    ]) {
      assert.deepEqual(describeStartupFailure(`Startup failed: ${message}`), { summary: message, details: '' });
    }
  });
});
