'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { describe, it } = require('node:test');

const {
  CODE_RULES,
  EXPORT_DIAGNOSTICS,
  RESTART_BACKEND,
  describeError,
  describeStartupFailure
} = require('../../ui/errors');

const ROOT = path.join(__dirname, '..', '..');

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
      ['CUDA error: out of memory', 'The GPU or computer ran out of memory. Close other apps, then try again.'],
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

describe('describeError with an error_code', () => {
  const failure = (error_code, error = 'Backend text.', data) => ({ success: false, error, error_code, ...(data ? { data } : {}) });

  it('has a message for every code in docs/backend-api.md and every IPC code', () => {
    const docs = fs.readFileSync(path.join(ROOT, 'docs', 'backend-api.md'), 'utf-8');
    const table = docs.slice(docs.indexOf('| error_code | HTTP | Meaning |'), docs.indexOf('Where the load errors'));
    const backendCodes = [...table.matchAll(/^\| `([a-z_]+)` \|/gm)].map((match) => match[1]);
    assert.ok(backendCodes.length >= 20, backendCodes.join(', '));
    const ipcCodes = ['backend_unreachable', 'request_failed', 'file_missing', 'file_unreadable'];
    // lib/queue-item-results.js answers the per-item actions with these.
    const itemCodes = [...fs.readFileSync(path.join(ROOT, 'lib', 'queue-item-results.js'), 'utf-8')
      .matchAll(/errorCode: '([a-z_]+)'/g)].map((match) => match[1]);
    for (const code of [...backendCodes, ...ipcCodes, ...itemCodes]) {
      assert.ok(Object.prototype.hasOwnProperty.call(CODE_RULES, code), `no message for ${code}`);
      const described = describeError(failure(code, ''));
      assert.ok(described.summary.length > 10 && described.summary !== 'Something went wrong.', code);
      assert.match(described.summary, /[.)]$/, code);
    }
  });

  it('says what to do for each kind of failure', () => {
    const cases = [
      [failure('unsupported_file', 'Unsupported file type ".txt". Supported: PDF, PNG, JPEG, GIF, BMP and WebP.'),
        'This file is not a supported image or PDF. Use a JPG, JPEG, PNG, GIF, BMP, WEBP or PDF file.'],
      [failure('unsupported_file', 'Unsupported or corrupt image: cannot identify image file'),
        'This file is not a supported image or PDF. Use a JPG, JPEG, PNG, GIF, BMP, WEBP or PDF file.'],
      // The backend's specific reason is kept, not replaced by a list of types the file already has.
      [failure('unsupported_file', 'The file is empty.'), 'The file is empty.'],
      [failure('unsupported_file', 'The file is a PDF but its name does not end in .pdf.'),
        'The file is a PDF but its name does not end in .pdf.'],
      [failure('pdf_invalid'), "This PDF can't be read. It may be damaged or password-protected. Remove the password or use another copy."],
      [failure('busy', 'Another job is running', { running_job: 'ocr' }), 'Another OCR run is in progress. Wait for it to finish, then try again.'],
      [failure('busy', 'Cannot clear queue while processing'), 'The queue is running. Wait for it to finish or cancel it, then try again.'],
      [failure('too_large', 'The queue is full (1000 items); clear finished items first.'), 'The queue is full. Process or clear it, then add the rest.'],
      [failure('too_large', 'x', { queue_full: true }), 'The queue is full. Process or clear it, then add the rest.'],
      [failure('too_large', 'The PDF has 900 pages; the limit is 500'), 'The PDF has 900 pages; the limit is 500. Use a smaller file or fewer pages.'],
      [failure('invalid_parameter', 'Page 9 is out of range (1-3)'), 'Page 9 is out of range (1-3). Change the setting, then try again.'],
      [failure('not_retryable'), 'Only failed or canceled items can be retried.'],
      [failure('input_missing'), "The uploaded copy of this file is gone, so it can't run again. Remove it and add the file to the queue again."],
      [failure('offline_model_missing'), "The model isn't downloaded yet and huggingface.co can't be reached. Connect to the internet, then load the model again."],
      [failure('cancelled', 'Model loading was cancelled.'), 'Model loading was canceled. Choose Load Model to start it again.'],
      [failure('folder_missing'), 'The results folder of this item was moved or deleted.'],
      [failure('result_too_large', 'This result is too large to copy.'), 'This result is too large to copy. Open its folder instead.'],
      [failure('file_missing', 'The result file of this item was moved or deleted.'), 'The result file of this item was moved or deleted.'],
      [failure('file_missing', 'File not found: scan.png'), 'The file was moved or deleted. Select it again.']
    ];
    for (const [error, summary] of cases) {
      assert.equal(describeError(error).summary, summary, `${error.error_code}: ${error.error}`);
    }
  });

  it('keeps the backend text as details', () => {
    const described = describeError(failure('download_failed', 'The download stalled for 300 s.'));
    assert.match(described.summary, /^The model download failed\./);
    assert.equal(described.details, 'The download stalled for 300 s.');
    assert.equal(describeError(failure('not_retryable', '')).details, '');
  });

  it('shows the install steps the backend gives for Tesseract', () => {
    const text = 'Searchable PDF export needs Tesseract OCR. Install it with Homebrew: brew install tesseract';
    assert.equal(describeError(failure('tesseract_missing', text)).summary, `${text}.`);
    assert.equal(describeError(failure('tesseract_missing', '')).summary, 'Searchable PDFs need Tesseract OCR, which is not installed.');
  });

  it('offers Restart or Export Diagnostics as the next step', () => {
    assert.equal(describeError(failure('backend_unreachable', 'connect ECONNREFUSED 127.0.0.1:5000')).action, RESTART_BACKEND);
    assert.equal(describeError(failure('internal_error', 'KeyError: x')).action, EXPORT_DIAGNOSTICS);
    assert.equal(describeError(failure('load_failed', 'Broken install')).action, EXPORT_DIAGNOSTICS);
    assert.equal(describeError(failure('pdf_invalid')).action, null);
  });

  it('lets the text name the cause for generic codes', () => {
    const oom = describeError(failure('ocr_failed', 'CUDA error: out of memory'));
    assert.equal(oom.summary, 'The GPU or computer ran out of memory. Close other apps, then try again.');
    const auth = describeError(failure('request_failed', 'Request failed with status code 403'));
    assert.equal(auth.action, RESTART_BACKEND);
    // A specific code is not overridden by words in its message.
    assert.equal(describeError(failure('pdf_invalid', 'ENOENT while reading')).summary.startsWith("This PDF can't be read"), true);
  });

  it('names the supported types it is given, and treats unknown codes like plain text', () => {
    assert.equal(describeError(failure('unsupported_file', 'Unsupported file type ".txt".'), { typesLabel: 'PNG or PDF' }).summary,
      'This file is not a supported image or PDF. Use a PNG or PDF file.');
    assert.deepEqual(describeError(failure('brand_new_code', 'Something specific happened')), {
      summary: 'Something specific happened', details: '', action: null
    });
    assert.deepEqual(describeError({ success: false }), { summary: 'Something went wrong.', details: '', action: null });
    const thrown = new Error('Model loading failed.');
    thrown.error_code = 'download_failed';
    assert.match(describeError(thrown).summary, /^The model download failed/);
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
