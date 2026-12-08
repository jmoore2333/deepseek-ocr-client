'use strict';

// Helpers for the main process's requests to the OCR backend: readable error
// results that keep the backend's error_code, upload batches that stay well
// under the backend's request limits, and merging per-batch queue results.
// See docs/backend-api.md for the error codes.

// The backend refuses bodies above DEEPSEEK_OCR_MAX_UPLOAD_MB (512 MB by
// default) and parses at most 200 form parts; batches stay far below both.
const MAX_FILES_PER_UPLOAD = 50;
const MAX_BYTES_PER_UPLOAD = 64 * 1024 * 1024;

/** The JSON object in an axios response body (object, string, Buffer or ArrayBuffer), else null. */
function decodeResponseBody(data) {
  if (data === null || data === undefined) {
    return null;
  }
  let text;
  if (typeof data === 'string') {
    text = data;
  } else if (Buffer.isBuffer(data)) {
    text = data.toString('utf8');
  } else if (data instanceof ArrayBuffer) {
    text = Buffer.from(data).toString('utf8');
  } else if (ArrayBuffer.isView(data)) {
    text = Buffer.from(data.buffer, data.byteOffset, data.byteLength).toString('utf8');
  } else if (typeof data === 'object') {
    return Array.isArray(data) ? null : data;
  } else {
    return null;
  }
  try {
    const parsed = JSON.parse(text);
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

function textOrNull(value) {
  return typeof value === 'string' && value.trim() ? value.trim() : null;
}

// Errors of a local file that could not be read before anything was sent.
const FILE_ERROR_CODES = new Set(['ENOENT', 'EACCES', 'EPERM', 'EISDIR', 'EMFILE']);

/**
 * IPC failure result for an axios error: { success: false, error, error_code, http_status?, data? }.
 * error is the backend's message when it sent one; error_code is the backend's
 * code, else 'request_failed' (an answer without one), 'file_unreadable' (an
 * input file failed before sending) or 'backend_unreachable'.
 */
function backendFailure(error, fallbackMessage = 'The OCR backend request failed.') {
  const response = error && error.response;
  const body = response ? decodeResponseBody(response.data) : null;
  const message = (body && (textOrNull(body.message) || textOrNull(body.error)))
    || textOrNull(error && error.message)
    || fallbackMessage;
  let errorCode = body && textOrNull(body.error_code);
  if (!errorCode) {
    if (response) {
      errorCode = 'request_failed';
    } else if (error && !error.request && FILE_ERROR_CODES.has(error.code)) {
      errorCode = 'file_unreadable';
    } else {
      errorCode = 'backend_unreachable';
    }
  }
  const result = { success: false, error: message, error_code: errorCode };
  if (response && Number.isInteger(response.status)) {
    result.http_status = response.status;
  }
  if (body) {
    result.data = body;
  }
  return result;
}

/**
 * Split files ([{ path, size }]) into upload batches of at most maxFiles files
 * and maxBytes bytes, keeping their order. A file larger than maxBytes goes alone.
 */
function planUploadBatches(files, { maxFiles = MAX_FILES_PER_UPLOAD, maxBytes = MAX_BYTES_PER_UPLOAD } = {}) {
  const batches = [];
  let current = [];
  let currentBytes = 0;
  for (const file of files) {
    const size = Number.isFinite(file.size) && file.size > 0 ? file.size : 0;
    if (current.length && (current.length >= maxFiles || currentBytes + size > maxBytes)) {
      batches.push(current);
      current = [];
      currentBytes = 0;
    }
    current.push(file);
    currentBytes += size;
  }
  if (current.length) {
    batches.push(current);
  }
  return batches;
}

/** Content-Length of a form-data body; files appended as read streams are measured with fs.stat. */
function formDataLength(formData) {
  return new Promise((resolve, reject) => {
    formData.getLength((error, length) => (error ? reject(error) : resolve(length)));
  });
}

/**
 * POST a form-data body with an explicit Content-Length, so file streams are
 * sent as a plain (not chunked) request the backend can check against its limit.
 */
async function postFormData(client, url, formData, options = {}) {
  const headers = { ...formData.getHeaders(), 'Content-Length': await formDataLength(formData), ...options.headers };
  return client.post(url, formData, { maxContentLength: Infinity, maxBodyLength: Infinity, ...options, headers });
}

/** Skipped entries for files that never reached the backend or whose whole batch was refused. */
function skippedEntries(files, reason, errorCode) {
  return files.map((file) => ({ filename: file.name, reason, error_code: errorCode }));
}

/**
 * Combine per-batch /queue/add outcomes into one IPC result.
 * outcomes: [{ ok: true, data } | { ok: false, failure, files }] in batch order;
 * preSkipped: entries for files that could not be read.
 */
function mergeQueueAddOutcomes(outcomes, preSkipped = []) {
  const merged = { added: 0, files: [], skipped: [...preSkipped], queue_length: null, requested_settings: null };
  let firstFailure = null;
  for (const outcome of outcomes) {
    if (outcome.ok) {
      const data = outcome.data || {};
      merged.added += Number(data.added) || 0;
      merged.files.push(...(Array.isArray(data.files) ? data.files : []));
      merged.skipped.push(...(Array.isArray(data.skipped) ? data.skipped : []));
      if (Number.isInteger(data.queue_length)) {
        merged.queue_length = data.queue_length;
      }
      merged.requested_settings = data.requested_settings || merged.requested_settings;
      continue;
    }
    const failure = outcome.failure;
    firstFailure = firstFailure || failure;
    const reported = failure.data && Array.isArray(failure.data.skipped) ? failure.data.skipped : null;
    if (reported && reported.length) {
      merged.skipped.push(...reported);
    } else {
      merged.skipped.push(...skippedEntries(outcome.files || [], failure.error, failure.error_code));
    }
  }
  if (merged.added > 0) {
    return { success: true, data: merged };
  }
  const failure = firstFailure || {
    error: merged.skipped.length ? 'None of the files could be added to the queue.' : 'No files were selected.',
    error_code: merged.skipped.length ? (merged.skipped[0].error_code || 'unsupported_file') : 'no_file'
  };
  return { success: false, error: failure.error, error_code: failure.error_code, data: merged };
}

module.exports = {
  MAX_BYTES_PER_UPLOAD,
  MAX_FILES_PER_UPLOAD,
  backendFailure,
  decodeResponseBody,
  formDataLength,
  mergeQueueAddOutcomes,
  planUploadBatches,
  postFormData,
  skippedEntries
};
