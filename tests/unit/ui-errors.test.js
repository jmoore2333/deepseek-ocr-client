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
});
