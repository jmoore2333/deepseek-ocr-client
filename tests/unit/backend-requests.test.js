'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const { describe, it } = require('node:test');
const axios = require('axios');
const FormData = require('form-data');

const {
  MAX_BYTES_PER_UPLOAD,
  MAX_FILES_PER_UPLOAD,
  backendFailure,
  decodeResponseBody,
  mergeQueueAddOutcomes,
  planUploadBatches,
  postFormData
} = require('../../lib/backend-requests');

const ERROR_BODY = {
  success: false,
  status: 'error',
  error_code: 'language_missing',
  error: 'Tesseract has no language data for deu.',
  message: 'Tesseract has no language data for deu.'
};

describe('decodeResponseBody', () => {
  it('reads JSON from every axios body type', () => {
    const json = JSON.stringify(ERROR_BODY);
    assert.deepEqual(decodeResponseBody(ERROR_BODY), ERROR_BODY);
    assert.deepEqual(decodeResponseBody(json), ERROR_BODY);
    assert.deepEqual(decodeResponseBody(Buffer.from(json)), ERROR_BODY);
    const arrayBuffer = new TextEncoder().encode(json).buffer;
    assert.deepEqual(decodeResponseBody(arrayBuffer), ERROR_BODY);
    assert.deepEqual(decodeResponseBody(new Uint8Array(arrayBuffer)), ERROR_BODY);
  });

  it('returns null for non-JSON and non-object bodies', () => {
    assert.equal(decodeResponseBody(Buffer.from('%PDF-1.7 binary')), null);
    assert.equal(decodeResponseBody('<html>Bad gateway</html>'), null);
    assert.equal(decodeResponseBody('[1, 2]'), null);
    assert.equal(decodeResponseBody([1, 2]), null);
    assert.equal(decodeResponseBody('null'), null);
    assert.equal(decodeResponseBody(undefined), null);
    assert.equal(decodeResponseBody(42), null);
  });
});

describe('backendFailure', () => {
  it('keeps the backend message, error_code, status and body', () => {
    const error = new Error('Request failed with status code 400');
    error.response = { status: 400, data: Buffer.from(JSON.stringify(ERROR_BODY)) };
    assert.deepEqual(backendFailure(error), {
      success: false,
      error: 'Tesseract has no language data for deu.',
      error_code: 'language_missing',
      http_status: 400,
      data: ERROR_BODY
    });
  });

  it('falls back to the older error field and to request_failed', () => {
    const error = new Error('Request failed with status code 403');
    error.response = { status: 403, data: { success: false, error: 'Forbidden' } };
    const result = backendFailure(error);
    assert.equal(result.error, 'Forbidden');
    assert.equal(result.error_code, 'request_failed');

    const htmlError = new Error('Request failed with status code 502');
    htmlError.response = { status: 502, data: '<html>proxy</html>' };
    assert.equal(backendFailure(htmlError).error, 'Request failed with status code 502');
    assert.equal('data' in backendFailure(htmlError), false);
  });

  it('reports a backend that did not answer', () => {
    const error = new Error('connect ECONNREFUSED 127.0.0.1:5000');
    error.code = 'ECONNREFUSED';
    assert.deepEqual(backendFailure(error), {
      success: false,
      error: 'connect ECONNREFUSED 127.0.0.1:5000',
      error_code: 'backend_unreachable'
    });
    assert.equal(backendFailure(null, 'Fallback').error, 'Fallback');
    assert.equal(backendFailure(new Error('The OCR backend is not running.')).error_code, 'backend_unreachable');
  });

  it('tells an unreadable input file from an unreachable backend', () => {
    const fileError = Object.assign(new Error("ENOENT: no such file or directory, stat '/in/a.png'"), { code: 'ENOENT' });
    assert.equal(backendFailure(fileError).error_code, 'file_unreadable');
    const sent = Object.assign(new Error('socket hang up'), { code: 'ECONNRESET', request: {} });
    assert.equal(backendFailure(sent).error_code, 'backend_unreachable');
  });
});

describe('planUploadBatches', () => {
  const file = (name, size) => ({ name, path: `/in/${name}`, size });

  it('keeps small selections in one batch', () => {
    const files = [file('a.png', 10), file('b.pdf', 20)];
    assert.deepEqual(planUploadBatches(files), [files]);
    assert.deepEqual(planUploadBatches([]), []);
  });

  it('splits by file count and by bytes, in order', () => {
    const many = Array.from({ length: MAX_FILES_PER_UPLOAD * 2 + 1 }, (_, index) => file(`${index}.png`, 1));
    const batches = planUploadBatches(many);
    assert.deepEqual(batches.map((batch) => batch.length), [MAX_FILES_PER_UPLOAD, MAX_FILES_PER_UPLOAD, 1]);
    assert.deepEqual(batches.flat(), many);

    const big = [file('a', 40), file('b', 40), file('c', 10), file('d', 200), file('e', 1)];
    assert.deepEqual(planUploadBatches(big, { maxBytes: 64 }).map((batch) => batch.map((entry) => entry.name)),
      [['a'], ['b', 'c'], ['d'], ['e']]);
    assert.ok(MAX_BYTES_PER_UPLOAD < 512 * 1024 * 1024);
  });
});

describe('mergeQueueAddOutcomes', () => {
  it('keeps earlier batches when the backend goes away and lists the files not sent', () => {
    const gone = { success: false, error: 'connect ECONNREFUSED 127.0.0.1:5000', error_code: 'backend_unreachable' };
    const result = mergeQueueAddOutcomes([
      { ok: true, data: { added: 1, files: [{ id: 1 }], skipped: [], queue_length: 1 } },
      { ok: false, failure: gone, files: [{ name: 'b.png' }] },
      { ok: false, failure: gone, files: [{ name: 'c.png' }] }
    ]);
    assert.equal(result.success, true);
    assert.equal(result.data.added, 1);
    assert.deepEqual(result.data.skipped, [
      { filename: 'b.png', reason: gone.error, error_code: 'backend_unreachable' },
      { filename: 'c.png', reason: gone.error, error_code: 'backend_unreachable' }
    ]);
  });

  it('adds up successful batches and keeps every skipped file', () => {
    const result = mergeQueueAddOutcomes([
      { ok: true, data: { added: 2, files: [{ id: 1 }, { id: 2 }], skipped: [], queue_length: 2,
        requested_settings: { base_size: 1024 } } },
      { ok: true, data: { added: 1, files: [{ id: 3 }], skipped: [{ filename: 'x.txt', error_code: 'unsupported_file' }],
        queue_length: 3 } }
    ], [{ filename: 'gone.png', reason: 'File not found', error_code: 'file_missing' }]);
    assert.equal(result.success, true);
    assert.equal(result.data.added, 3);
    assert.deepEqual(result.data.files.map((entry) => entry.id), [1, 2, 3]);
    assert.deepEqual(result.data.skipped.map((entry) => entry.filename), ['gone.png', 'x.txt']);
    assert.equal(result.data.queue_length, 3);
    assert.deepEqual(result.data.requested_settings, { base_size: 1024 });
  });

  it('turns refused batches into skipped files and fails when nothing was added', () => {
    const full = { success: false, error: 'The queue is full (1000 items).', error_code: 'too_large', http_status: 413,
      data: { success: false } };
    const result = mergeQueueAddOutcomes([{ ok: false, failure: full, files: [{ name: 'a.png' }, { name: 'b.png' }] }]);
    assert.equal(result.success, false);
    assert.equal(result.error, 'The queue is full (1000 items).');
    assert.equal(result.error_code, 'too_large');
    assert.deepEqual(result.data.skipped, [
      { filename: 'a.png', reason: 'The queue is full (1000 items).', error_code: 'too_large' },
      { filename: 'b.png', reason: 'The queue is full (1000 items).', error_code: 'too_large' }
    ]);
  });

  it('uses the per-file reasons a refused batch reports', () => {
    const refused = { success: false, error: 'None of the files can be processed.', error_code: 'unsupported_file',
      data: { skipped: [{ filename: 'a.txt', reason: 'Unsupported file type', error_code: 'unsupported_file' }] } };
    const result = mergeQueueAddOutcomes([
      { ok: true, data: { added: 1, files: [{ id: 1 }], skipped: [] } },
      { ok: false, failure: refused, files: [{ name: 'a.txt' }] }
    ]);
    assert.equal(result.success, true);
    assert.deepEqual(result.data.skipped.map((entry) => entry.reason), ['Unsupported file type']);
  });

  it('describes a selection where no file could be read', () => {
    const result = mergeQueueAddOutcomes([], [{ filename: 'gone.png', reason: 'File not found', error_code: 'file_missing' }]);
    assert.equal(result.success, false);
    assert.equal(result.error_code, 'file_missing');
    assert.equal(mergeQueueAddOutcomes([]).error_code, 'no_file');
  });
});

describe('postFormData', () => {
  it('sends file streams with a Content-Length instead of chunked encoding', async () => {
    const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'backend-requests-'));
    const filePath = path.join(folder, 'scan.png');
    fs.writeFileSync(filePath, Buffer.alloc(300 * 1024, 7));
    const seen = {};
    const server = http.createServer((request, response) => {
      let received = 0;
      request.on('data', (chunk) => { received += chunk.length; });
      request.on('end', () => {
        seen.contentLength = request.headers['content-length'];
        seen.transferEncoding = request.headers['transfer-encoding'];
        seen.received = received;
        response.setHeader('Content-Type', 'application/json');
        response.end(JSON.stringify({ success: true }));
      });
    });
    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    try {
      const client = axios.create({ baseURL: `http://127.0.0.1:${server.address().port}`, proxy: false });
      const formData = new FormData();
      formData.append('image', fs.createReadStream(filePath), { filename: 'scan.png', contentType: 'image/png' });
      formData.append('prompt_type', 'document');
      const response = await postFormData(client, '/ocr', formData);
      assert.deepEqual(response.data, { success: true });
      assert.equal(seen.transferEncoding, undefined);
      assert.equal(Number(seen.contentLength), seen.received);
      assert.ok(seen.received > 300 * 1024);
    } finally {
      server.close();
      fs.rmSync(folder, { recursive: true, force: true });
    }
  });
});
