#!/usr/bin/env node
/* eslint-disable no-console */
// Mock OCR backend for the e2e tests. It follows the backend connection
// contract like backend/ocr_server.py does:
// - binds 127.0.0.1 on DEEPSEEK_OCR_PORT (0 or unset: OS-assigned); on bind
//   failure prints `DEEPSEEK_OCR_BIND_ERROR: <detail>` to stderr and exits 98;
// - checks every request, /health included, in this order: Origin header
//   present -> 403, Host not 127.0.0.1:<port>/localhost:<port> -> 403,
//   X-DeepSeek-Token mismatch -> 401;
// - sends Cache-Control: no-store and X-Content-Type-Options: nosniff on every
//   response and no CORS headers;
// - reports instance and app_version on /health;
// - writes the discovery file after binding and removes it on clean exit.
//
// Its routes follow docs/backend-api.md: error bodies with error_code, one
// job at a time (409 busy), loading stages with download progress and cancel,
// truncation fields, result files on disk for single OCR and every queue item,
// Retry Failed, and searchable PDF capabilities and errors. Inference is
// simulated: every PDF has 3 pages, and sizes follow the OCR-2 rules (the MLX
// base_size rule is not simulated).
//
// Like the real backend it logs to stderr (file names included) and prints the
// model's token stream to stdout.
//
// Test switches (environment):
//   MOCK_WRONG_INSTANCE=1               /health reports another instance id
//   MOCK_DOCUMENT_MARKDOWN_FILE=<file>   document-mode OCR returns this markdown
//   MOCK_DOCUMENT_FIGURES_DIR=<dir>      document-mode OCR saves copies of the files
//                                        in <dir> as the run's figures (images/)
//   MOCK_BIND_ERROR_ONCE_FILE=<file>     if <file> does not exist yet: create it,
//                                        then fail like a taken port (exit 98)
//   MOCK_IMPORT_ERROR_ONCE_FILE=<file>   likewise, but fail like a missing Python
//                                        package (traceback, exit 1)
//   MOCK_LOAD_ERROR_CODE=<code>          loading fails with this error_code:
//                                        unsupported_hardware at once (422), the
//                                        others after the resolving stage
//   MOCK_SLOW_DOWNLOAD=1                 loading stays in the downloading stage,
//                                        with byte progress, until it is cancelled
//   MOCK_TESSERACT_MISSING=1             searchable PDF export has no Tesseract
//   MOCK_STARTUP_DELAY_MS=<ms>           wait this long before binding (slow start)
//   MOCK_MODEL_LOAD_HOLD_FILE=<file>     model loading stays at 'loading' while
//                                        <file> exists (a stuck first load)
//   MOCK_OCR_RESPONSE_FILE=<file>        JSON object keyed by prompt type; the
//                                        entry is merged into the /ocr result
//                                        (its raw_tokens are also streamed)
//   MOCK_OCR_ERROR_MESSAGE=<text>        /ocr fails (ocr_failed, HTTP 500) with
//                                        this message
//   MOCK_REQUEST_LOG_FILE=<file>         append one JSON line per /ocr and
//                                        /queue/add request with its form fields
// File names: an upload whose name contains 'mock-fail' fails inference
// (ocr_failed, or a failed queue item); 'mock-truncated' comes back truncated.

const crypto = require('crypto');
const fs = require('fs');
const http = require('http');
const path = require('path');

const HOST = '127.0.0.1';
const BIND_ERROR_EXIT_CODE = 98;
const TOKEN_HEADER = 'x-deepseek-token';
const REQUESTED_PORT = Number(process.env.DEEPSEEK_OCR_PORT || process.env.MOCK_BACKEND_PORT || 0);
const API_TOKEN = process.env.DEEPSEEK_OCR_API_TOKEN || crypto.randomBytes(32).toString('hex');
const INSTANCE_ID = process.env.DEEPSEEK_OCR_INSTANCE_ID || crypto.randomUUID();
const APP_VERSION = process.env.DEEPSEEK_OCR_APP_VERSION || 'dev';
const DATA_DIR = process.env.DEEPSEEK_OCR_DATA_DIR || process.env.DEEPSEEK_OCR_CACHE_DIR || '';
const OUTPUT_DIR = DATA_DIR ? path.join(DATA_DIR, 'outputs') : '';
const MODEL_CACHE_DIR = process.env.DEEPSEEK_OCR_MODEL_CACHE_DIR || (DATA_DIR ? path.join(DATA_DIR, 'models') : '');
// Only written when main names it: a standalone mock run must not touch a real profile.
const DISCOVERY_FILE = process.env.DEEPSEEK_OCR_DISCOVERY_FILE || '';
const LOG_TAIL_LIMIT = 200;
const MODEL_NAME = 'mock/deepseek-ocr';
const MODEL_REVISION = '0'.repeat(40);
const MOCK_PDF_PAGES = 3;
const MOCK_TOKEN_CAP = 4096;
const PROMPT_TYPES = new Set(['document', 'ocr', 'free', 'figure', 'describe']);
const INPUT_KINDS = {
  '.pdf': 'pdf',
  '.png': 'image',
  '.jpg': 'image',
  '.jpeg': 'image',
  '.gif': 'image',
  '.bmp': 'image',
  '.webp': 'image'
};
const LOAD_ERROR_STATUS = {
  unsupported_hardware: 422,
  offline_model_missing: 503,
  download_failed: 502,
  load_failed: 500,
  cancelled: 409
};
const MOCK_DOWNLOAD_TOTAL_BYTES = 6 * 1024 * 1024 * 1024;
const MOCK_DOWNLOAD_FILES = 8;
const TESSERACT_LANGUAGES = ['deu', 'eng'];

// 1x1 PNG, served as the page currently being processed.
const PAGE_IMAGE_PNG = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAFhQJ/lQ1xXwAAAABJRU5ErkJggg==',
  'base64'
);
const CONTENT_TYPES = {
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.gif': 'image/gif',
  '.webp': 'image/webp',
  '.md': 'text/markdown; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
  '.json': 'application/json; charset=utf-8'
};

let boundPort = null;
let modelLoaded = false;
let modelLoading = false;
let loadPromise = null;
let loadCancelRequested = false;
let lastLoadError = null;
let activeJob = null;
let queueProcessing = false;
let queuePaused = false;
let queueCancelRequested = false;
let queueItems = [];
let nextQueueId = 0;
const logTail = [];

let progressData = {
  status: 'idle',
  stage: '',
  message: '',
  progress_percent: 0,
  chars_generated: 0,
  raw_token_stream: '',
  current_page_image: '',
  job_id: null,
  job_kind: null,
  timestamp: Date.now() / 1000
};

function nowSeconds() {
  return Date.now() / 1000;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// Python logging goes to stderr; keep a tail for /diagnostics like the real backend.
function log(level, message) {
  const line = `${new Date().toISOString()} - mock_backend - ${level} - ${message}`;
  logTail.push(line);
  if (logTail.length > LOG_TAIL_LIMIT) {
    logTail.shift();
  }
  process.stderr.write(`${line}\n`);
}

// What the model code prints while it generates: the document text itself.
function printTokenStream(text) {
  process.stdout.write(`${text}\n`);
}

// extra: optional fields (error_code, error, download_*), only while they apply.
function updateProgress(status, stage = '', message = '', progressPercent = 0, charsGenerated = 0, rawTokenStream = '', currentPageImage = '', extra = {}) {
  progressData = {
    status,
    stage,
    message,
    progress_percent: Math.max(0, Math.min(100, Math.round(progressPercent))),
    chars_generated: charsGenerated,
    raw_token_stream: rawTokenStream,
    current_page_image: currentPageImage,
    job_id: activeJob ? activeJob.id : null,
    job_kind: activeJob ? activeJob.kind : null,
    timestamp: nowSeconds(),
    ...extra
  };
}

function parseMultipartField(bodyText, fieldName, fallback = '') {
  const pattern = new RegExp(`name="${fieldName}"\\r\\n\\r\\n([^\\r\\n]*)`, 'i');
  const match = pattern.exec(bodyText);
  return match ? match[1].trim() : fallback;
}

function parseMultipartFilenames(bodyText) {
  const names = [];
  const regex = /filename="([^"]+)"/gi;
  let match = regex.exec(bodyText);
  while (match) {
    names.push(Buffer.from(match[1], 'latin1').toString('utf8'));
    match = regex.exec(bodyText);
  }
  return names;
}

function buildMockRawTokens() {
  return [
    '<|ref|>title<|/ref|><|det|>[[70, 70, 930, 180]]<|/det|>DeepSeek OCR Mock',
    '<|ref|>text<|/ref|><|det|>[[90, 230, 910, 380]]<|/det|>This is a synthetic OCR response for end-to-end testing.'
  ].join('\n');
}

function readDocumentMarkdownOverride() {
  const filePath = process.env.MOCK_DOCUMENT_MARKDOWN_FILE;
  return filePath ? fs.readFileSync(filePath, 'utf-8') : null;
}

function readOcrResponseOverride(promptType) {
  const filePath = process.env.MOCK_OCR_RESPONSE_FILE;
  if (!filePath) {
    return null;
  }
  const overrides = JSON.parse(fs.readFileSync(filePath, 'utf-8'));
  const entry = overrides && Object.prototype.hasOwnProperty.call(overrides, promptType) ? overrides[promptType] : null;
  return entry && typeof entry === 'object' ? entry : null;
}

function logRequest(route, bodyText) {
  const filePath = process.env.MOCK_REQUEST_LOG_FILE;
  if (!filePath) {
    return;
  }
  const record = {
    route,
    filenames: parseMultipartFilenames(bodyText),
    prompt_type: parseMultipartField(bodyText, 'prompt_type', null),
    base_size: parseMultipartField(bodyText, 'base_size', null),
    image_size: parseMultipartField(bodyText, 'image_size', null),
    crop_mode: parseMultipartField(bodyText, 'crop_mode', null),
    pdf_page_range: parseMultipartField(bodyText, 'pdf_page_range', null)
  };
  fs.appendFileSync(filePath, `${JSON.stringify(record)}\n`);
}

// Waits while markerFile exists (calling onHold every 100 ms) or until stop() is true.
async function holdWhileMarkerExists(markerFile, onHold, stop = () => false) {
  while (markerFile && fs.existsSync(markerFile) && !stop()) {
    onHold();
    await sleep(100);
  }
}

function inputKind(filename) {
  return INPUT_KINDS[path.extname(filename).toLowerCase()] || null;
}

function unsupportedFileMessage(filename) {
  return `Unsupported file type "${path.extname(filename) || filename}". Supported: PDF, PNG, JPEG, GIF, BMP and WebP.`;
}

// The OCR-2 encodable views: crop on -> base 1024 (768 when 768 or less was asked) + 768 tiles; off -> one 1024 view.
function appliedSizes(options, isPdf) {
  const crop = isPdf ? false : options.crop_mode;
  const applied = crop
    ? { base_size: options.base_size <= 768 ? 768 : 1024, image_size: 768, crop_mode: true }
    : { base_size: 1024, image_size: 1024, crop_mode: false };
  const warnings = [];
  if (isPdf && (options.crop_mode || options.base_size !== 1024)) {
    warnings.push('PDF fast mode: each page is read as one 1024 px view with Crop mode off (DEEPSEEK_OCR_PDF_FAST_MODE=0 uses your settings).');
  }
  const changes = [];
  if (applied.base_size !== options.base_size) {
    changes.push(`base_size ${options.base_size} -> ${applied.base_size}`);
  }
  if (applied.image_size !== options.image_size) {
    changes.push(`image_size ${options.image_size} -> ${applied.image_size}`);
  }
  if (changes.length) {
    warnings.push(`Adjusted to sizes the model can encode: ${changes.join(', ')}.`);
  }
  return { applied, warnings };
}

// { prompt_type, base_size, image_size, crop_mode, pdf_page_range } or { error }.
function parseOcrOptions(bodyText) {
  const promptType = parseMultipartField(bodyText, 'prompt_type', 'document') || 'document';
  if (!PROMPT_TYPES.has(promptType)) {
    return { error: `Unknown prompt_type '${promptType}'; use one of: ${[...PROMPT_TYPES].join(', ')}.` };
  }
  const sizes = {};
  for (const [name, fallback] of [['base_size', 1024], ['image_size', 768]]) {
    const text = parseMultipartField(bodyText, name, '');
    const value = text === '' ? fallback : Number(text);
    // Same range as ocr_inputs.parse_size (values are coerced to encodable views afterwards).
    if (!Number.isInteger(value) || value < 64 || value > 8192) {
      return { error: `${name} must be a whole number between 64 and 8192, got '${text}'.` };
    }
    sizes[name] = value;
  }
  const cropText = parseMultipartField(bodyText, 'crop_mode', 'true').toLowerCase();
  if (!['1', 'true', 'yes', 'on', '0', 'false', 'no', 'off'].includes(cropText)) {
    return { error: `Invalid boolean value '${cropText}'.` };
  }
  return {
    prompt_type: promptType,
    base_size: sizes.base_size,
    image_size: sizes.image_size,
    crop_mode: ['1', 'true', 'yes', 'on'].includes(cropText),
    pdf_page_range: parseMultipartField(bodyText, 'pdf_page_range', '').trim() || null
  };
}

function requestedSettings(options) {
  return { base_size: options.base_size, image_size: options.image_size, crop_mode: options.crop_mode };
}

function truncationWarning(pageLabel) {
  const where = pageLabel === undefined ? 'The output' : `Page ${pageLabel}`;
  return `${where} reached the ${MOCK_TOKEN_CAP}-token limit, so its text may be incomplete (raise DEEPSEEK_OCR_MAX_NEW_TOKENS or DEEPSEEK_OCR_PDF_MAX_NEW_TOKENS).`;
}

// Simulated inference for one upload: the fields every OCR result carries.
function mockOcrResult(filename, options) {
  const kind = inputKind(filename);
  const isPdf = kind === 'pdf';
  const truncated = filename.includes('mock-truncated');
  const rawTokens = buildMockRawTokens();
  const { applied, warnings } = appliedSizes(options, isPdf);
  const settings = { ...applied, max_new_tokens: MOCK_TOKEN_CAP };
  const result = { is_pdf: isPdf, raw_tokens: rawTokens, figures: [], applied_settings: settings, warnings };
  if (isPdf) {
    const labels = Array.from({ length: MOCK_PDF_PAGES }, (_, index) => index + 1);
    const pageTruncated = labels.map((label) => truncated && label === MOCK_PDF_PAGES);
    result.page_count = labels.length;
    result.page_labels = labels;
    result.page_texts = labels.map((label) => `Mock PDF OCR output page ${label}.`);
    // Like the real backend: raw_tokens is null for a PDF (the renderer draws raw_tokens over the one page it
    // shows); each page's tokens are in page_raw_tokens.
    result.raw_tokens = null;
    result.page_raw_tokens = labels.map(() => rawTokens);
    result.page_truncated = pageTruncated;
    result.truncated = pageTruncated.some(Boolean);
    if (truncated) {
      warnings.push(truncationWarning(MOCK_PDF_PAGES));
    }
    // Pages joined like ocr_postprocess.combine_page_texts.
    result.result = options.prompt_type === 'document'
      ? readDocumentMarkdownOverride()
        ?? labels.map((label, index) => `## Page ${label}\n\n${result.page_texts[index]}`).join('\n\n')
      : labels.map((label, index) => `--- Page ${label} ---\n${result.page_texts[index]}`).join('\n\n');
  } else {
    result.truncated = truncated;
    if (truncated) {
      warnings.push(truncationWarning());
    }
    result.result = options.prompt_type === 'document'
      ? readDocumentMarkdownOverride() ?? '# Mock OCR Output\n\nThis is a mock markdown OCR result.'
      : 'Mock plain-text OCR output for image input.';
  }
  return result;
}

// result.mmd (document) or result.txt, plus raw_tokens.txt for the grounding prompts (document, ocr), with
// '--- Page N ---' sections for a PDF, like ocr_postprocess.write_result_files; returns the file names.
function writeResultFiles(folder, promptType, result) {
  fs.mkdirSync(folder, { recursive: true });
  for (const name of ['result.mmd', 'result.txt', 'raw_tokens.txt']) {
    fs.rmSync(path.join(folder, name), { force: true });
  }
  const resultName = promptType === 'document' ? 'result.mmd' : 'result.txt';
  fs.writeFileSync(path.join(folder, resultName), result.result, 'utf-8');
  if (!['document', 'ocr'].includes(promptType)) {
    return [resultName];
  }
  const rawTokens = result.is_pdf
    ? result.page_raw_tokens.map((tokens, index) => `--- Page ${result.page_labels[index]} ---\n${tokens}`).join('\n\n')
    : result.raw_tokens;
  fs.writeFileSync(path.join(folder, 'raw_tokens.txt'), rawTokens, 'utf-8');
  return [resultName, 'raw_tokens.txt'];
}

function safeStem(filename) {
  const stem = path.basename(filename, path.extname(filename)).replace(/[<>:"/\\|?*\x00-\x1f\x7f\s]+/g, '_').slice(0, 48);
  return stem || 'file';
}

function publicQueueItem(item, includeResults = true) {
  const entry = {
    id: item.id,
    filename: item.filename,
    input_type: item.input_type,
    status: item.status,
    progress: item.progress,
    progress_detail: item.progress_detail,
    error: item.error,
    truncated: Boolean(item.truncated),
    warnings: [...(item.warnings || [])]
  };
  if (includeResults) {
    entry.output_dir = item.output_dir || null;
    entry.result_files = [...(item.result_files || [])];
  }
  if (item.input_type === 'pdf') {
    entry.page_truncated = [...(item.page_truncated || [])];
  }
  return entry;
}

// Diagnostics leave out includeResults, like the backend: result folders are named after the documents.
function queueSummary(includeResults = true) {
  const currentItem = queueItems.find((item) => item.status === 'processing');
  return {
    total: queueItems.length,
    pending: queueItems.filter((item) => item.status === 'pending').length,
    processing: queueItems.filter((item) => item.status === 'processing').length,
    completed: queueItems.filter((item) => item.status === 'completed').length,
    failed: queueItems.filter((item) => item.status === 'failed').length,
    paused: queuePaused,
    cancel_requested: queueCancelRequested,
    is_processing: queueProcessing,
    can_retry_failed: queueItems.some((item) => item.status === 'failed'),
    items: queueItems.map((item) => publicQueueItem(item, includeResults)),
    current_file: currentItem
      ? {
          id: currentItem.id,
          filename: currentItem.filename,
          prompt_type: currentItem.options.prompt_type,
          image_path: currentItem.current_image_path,
          progress: currentItem.progress,
          progress_detail: currentItem.progress_detail
        }
      : null
  };
}

function send(res, statusCode, body, contentType, extraHeaders = {}) {
  const headers = {
    'Cache-Control': 'no-store',
    'X-Content-Type-Options': 'nosniff',
    ...extraHeaders
  };
  if (contentType) {
    headers['Content-Type'] = contentType;
  }
  res.writeHead(statusCode, headers);
  res.end(body);
}

function sendJson(res, payload, statusCode = 200) {
  send(res, statusCode, JSON.stringify(payload), 'application/json; charset=utf-8');
}

// The real backend's error body: { success: false, status: 'error', error_code, error, message, ...extra }.
function sendError(res, statusCode, errorCode, message, extra = {}) {
  sendJson(res, { success: false, status: 'error', error_code: errorCode, error: message, message, ...extra }, statusCode);
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on('data', (chunk) => chunks.push(chunk));
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

function tokenMatches(value) {
  if (typeof value !== 'string') {
    return false;
  }
  // Equal-length digests keep the comparison constant-time.
  const given = crypto.createHash('sha256').update(value).digest();
  const expected = crypto.createHash('sha256').update(API_TOKEN).digest();
  return crypto.timingSafeEqual(given, expected);
}

// Returns true when the request was rejected (and answered).
function rejectUnauthorized(req, res) {
  if (req.headers.origin !== undefined) {
    sendJson(res, { success: false, error: 'cross-origin requests are not allowed' }, 403);
    return true;
  }
  const host = String(req.headers.host || '').toLowerCase();
  if (host !== `127.0.0.1:${boundPort}` && host !== `localhost:${boundPort}`) {
    sendJson(res, { success: false, error: 'invalid host' }, 403);
    return true;
  }
  if (!tokenMatches(req.headers[TOKEN_HEADER])) {
    sendJson(res, { success: false, error: 'unauthorized' }, 401);
    return true;
  }
  return false;
}

// /outputs/<relative path> inside the data root's outputs folder, or null.
function resolveOutputFile(pathname) {
  if (!OUTPUT_DIR) {
    return null;
  }
  let relativePath;
  try {
    relativePath = decodeURIComponent(pathname.slice('/outputs/'.length));
  } catch (error) {
    return null;
  }
  const outputRoot = path.resolve(OUTPUT_DIR);
  const filePath = path.resolve(outputRoot, relativePath);
  if (!filePath.startsWith(outputRoot + path.sep)) {
    return null;
  }
  return fs.statSync(filePath, { throwIfNoEntry: false })?.isFile() ? filePath : null;
}

// --- Jobs -------------------------------------------------------------------

function tryBeginJob(kind) {
  if (activeJob) {
    return null;
  }
  activeJob = { id: crypto.randomBytes(6).toString('hex'), kind };
  return activeJob;
}

function endJob(job) {
  if (activeJob === job) {
    activeJob = null;
  }
}

function sendBusy(res, wanted) {
  const running = activeJob ? activeJob.kind : null;
  const message = running === 'queue'
    ? 'The queue is processing. Wait for it to finish or cancel it first.'
    : 'Another OCR request is running. Wait for it to finish first.';
  sendError(res, 409, 'busy', message, { running_job: running, requested_job: wanted });
}

// --- Model loading ------------------------------------------------------------

function loadError(errorCode, message) {
  const error = new Error(message);
  error.errorCode = errorCode;
  return error;
}

function sendModelError(res, error) {
  sendError(res, LOAD_ERROR_STATUS[error.errorCode] || 500, error.errorCode || 'load_failed', error.message);
}

function mockLoadFailureMessage(errorCode) {
  switch (errorCode) {
    case 'unsupported_hardware':
      return 'No usable NVIDIA GPU was found (CPU-only computers are not supported). (mock)';
    case 'offline_model_missing':
      return 'The model is not downloaded yet and huggingface.co cannot be reached. (mock)';
    case 'download_failed':
      return 'The model download failed: the connection was reset. (mock)';
    default:
      return 'The model could not be loaded. (mock)';
  }
}

async function runModelLoad() {
  const failCode = process.env.MOCK_LOAD_ERROR_CODE || '';
  const slowDownload = process.env.MOCK_SLOW_DOWNLOAD === '1';
  updateProgress('loading', 'resolving', 'Checking the model files...', 5);
  await sleep(120);
  if (failCode) {
    throw loadError(failCode, mockLoadFailureMessage(failCode));
  }
  const steps = slowDownload ? Number.POSITIVE_INFINITY : 3;
  for (let step = 1; step <= steps; step += 1) {
    if (loadCancelRequested) {
      throw loadError('cancelled', 'The model download was cancelled.');
    }
    const bytes = Math.min(MOCK_DOWNLOAD_TOTAL_BYTES - 1, step * 64 * 1024 * 1024);
    const filesDone = Math.min(MOCK_DOWNLOAD_FILES - 1, step);
    updateProgress('loading', 'downloading', `Downloading the model: ${Math.round(bytes / 1048576)} MB`,
      10 + Math.min(60, step), 0, '', '', {
        download_bytes: bytes,
        download_total_bytes: MOCK_DOWNLOAD_TOTAL_BYTES,
        download_files_done: filesDone,
        download_files_total: MOCK_DOWNLOAD_FILES
      });
    await sleep(slowDownload ? 100 : 60);
  }
  if (loadCancelRequested) {
    throw loadError('cancelled', 'The model load was cancelled.');
  }
  updateProgress('loading', 'loading_weights', 'Loading the model weights...', 85);
  await sleep(120);
  await holdWhileMarkerExists(process.env.MOCK_MODEL_LOAD_HOLD_FILE, () => {
    updateProgress('loading', 'loading_weights', 'Loading the model weights...', 85);
  }, () => loadCancelRequested);
  if (loadCancelRequested) {
    throw loadError('cancelled', 'The model load was cancelled.');
  }
  modelLoaded = true;
  log('INFO', `Model loaded from ${MODEL_CACHE_DIR || 'the default cache'}`);
  updateProgress('loaded', 'complete', 'Model ready!', 100);
}

// Starts a load unless one runs or the model is loaded; throws unsupported_hardware at once.
function startModelLoad() {
  if (modelLoaded) {
    return 'loaded';
  }
  if (modelLoading) {
    return 'loading';
  }
  if (process.env.MOCK_LOAD_ERROR_CODE === 'unsupported_hardware') {
    const error = loadError('unsupported_hardware', mockLoadFailureMessage('unsupported_hardware'));
    lastLoadError = { error_code: error.errorCode, error: error.message };
    updateProgress('error', 'failed', error.message, 0, 0, '', '', { error_code: error.errorCode, error: error.message });
    throw error;
  }
  modelLoading = true;
  loadCancelRequested = false;
  lastLoadError = null;
  loadPromise = runModelLoad()
    .catch((error) => {
      lastLoadError = { error_code: error.errorCode || 'load_failed', error: error.message };
      log('ERROR', `Model load failed (${lastLoadError.error_code}): ${error.message}`);
      updateProgress('error', 'failed', error.message, 0, 0, '', '', lastLoadError);
    })
    .finally(() => {
      modelLoading = false;
    });
  return 'loading';
}

async function ensureModelLoaded() {
  if (modelLoaded) {
    return;
  }
  startModelLoad();
  await loadPromise;
  if (!modelLoaded) {
    throw loadError(lastLoadError?.error_code || 'load_failed', lastLoadError?.error || 'The model is not loaded.');
  }
}

// --- Queue --------------------------------------------------------------------

function writeItemMetadata(itemDir, item, result, status, error = null) {
  const metadata = {
    filename: item.filename,
    input_type: item.input_type,
    status,
    error,
    prompt_type: item.options.prompt_type,
    pdf_page_range: item.options.pdf_page_range,
    page_count: result ? (result.page_count || 1) : null,
    applied_settings: result ? result.applied_settings : {},
    truncated: Boolean(result && result.truncated),
    warnings: result ? result.warnings : [],
    result_files: result ? result.result_files : [],
    runtime_backend: 'mock',
    model: `${MODEL_NAME}@${MODEL_REVISION}`,
    processed_at: new Date().toISOString()
  };
  if (item.input_type === 'pdf') {
    metadata.page_truncated = result ? result.page_truncated : [];
  }
  fs.mkdirSync(itemDir, { recursive: true });
  fs.writeFileSync(path.join(itemDir, 'metadata.json'), JSON.stringify(metadata, null, 2), 'utf-8');
}

// <prefix>YYYYmmdd_HHMMSS_fff (UTC here), with _1, _2, ... when the name is taken:
// queue_ for a queue run, single_ for one /ocr request, as in ocr_server.create_run_folder.
function createRunFolder(prefix) {
  const stamp = new Date().toISOString().replace(/[-:]/g, '').replace('T', '_').replace('.', '_').replace('Z', '');
  const base = path.join(OUTPUT_DIR || DATA_DIR, `${prefix}${stamp}`);
  fs.mkdirSync(path.dirname(base), { recursive: true });
  for (let counter = 0; ; counter += 1) {
    const candidate = counter ? `${base}_${counter}` : base;
    try {
      fs.mkdirSync(candidate, { recursive: false });
      return candidate;
    } catch (error) {
      if (error.code !== 'EEXIST') {
        throw error;
      }
    }
  }
}

// One item; returns its results entry, or null when it was canceled between pages (back to pending).
async function processQueueItem(item, queueFolder, position, total) {
  const itemDir = path.join(queueFolder, `file_${String(item.id).padStart(3, '0')}_${safeStem(item.filename)}`);
  const pageCount = item.input_type === 'pdf' ? MOCK_PDF_PAGES : 1;
  const rawTokens = buildMockRawTokens();
  item.status = 'processing';
  item.error = null;
  // Like ocr_server.process_queue_item: the folder exists, and is reported, from the start.
  fs.mkdirSync(itemDir, { recursive: true });
  item.output_dir = itemDir;
  log('INFO', `Processing [${position + 1}/${total}] ${item.filename}`);

  for (let pageNum = 1; pageNum <= pageCount; pageNum += 1) {
    while (queuePaused && !queueCancelRequested) {
      item.progress_detail = `Page ${pageNum}/${pageCount} (Paused)`;
      await sleep(80);
    }
    if (queueCancelRequested && pageNum > 1) {
      writeItemMetadata(itemDir, item, null, 'canceled');
      Object.assign(item, {
        status: 'pending', progress: 0, progress_detail: null, current_image_path: null, output_dir: null, result_files: []
      });
      return null;
    }
    item.progress_detail = `Page ${pageNum}/${pageCount}`;
    item.current_image_path = null;
    for (let step = 1; step <= 5; step += 1) {
      item.progress = Math.min(Math.round((((pageNum - 1) + step / 5) / pageCount) * 100), 95);
      const overallProgress = Math.min(100, Math.round(((position + item.progress / 100) / Math.max(total, 1)) * 100));
      const charsGenerated = Math.round(rawTokens.length * (step / 5));
      updateProgress(
        'processing',
        'queue',
        `[${position + 1}/${total}] ${item.filename} (${item.progress_detail.toLowerCase()})`,
        overallProgress,
        charsGenerated,
        rawTokens.slice(0, charsGenerated)
      );
      await sleep(90);
    }
    printTokenStream(rawTokens);
  }

  if (item.filename.includes('mock-fail')) {
    const message = 'Simulated inference failure (mock)';
    log('ERROR', `Queue item ${item.id} failed: ${message}`);
    writeItemMetadata(itemDir, item, null, 'failed', message);
    Object.assign(item, {
      status: 'failed', error: message, progress_detail: null, current_image_path: null, output_dir: itemDir
    });
    return { id: item.id, filename: item.filename, status: 'failed', error: message, output_dir: itemDir };
  }
  const result = mockOcrResult(item.filename, item.options);
  result.result_files = writeResultFiles(itemDir, item.options.prompt_type, result);
  writeItemMetadata(itemDir, item, result, 'completed');
  Object.assign(item, {
    status: 'completed',
    progress: 100,
    progress_detail: null,
    current_image_path: null,
    output_dir: itemDir,
    result_files: result.result_files,
    truncated: result.truncated,
    page_truncated: result.page_truncated || null,
    warnings: result.warnings
  });
  const entry = {
    id: item.id,
    filename: item.filename,
    status: 'completed',
    output_dir: itemDir,
    result_files: result.result_files,
    truncated: result.truncated,
    warnings: result.warnings
  };
  if (item.input_type === 'pdf') {
    entry.page_truncated = result.page_truncated;
  }
  return entry;
}

async function processMockQueue() {
  if (!queueItems.some((item) => item.status === 'pending')) {
    return { results: [], queueFolder: null, canceled: false };
  }
  const queueFolder = createRunFolder('queue_');
  const results = [];
  let canceled = false;
  // Items added during the run are picked up; removed ones are skipped.
  for (;;) {
    if (queueCancelRequested) {
      canceled = true;
      break;
    }
    const item = queueItems.find((entry) => entry.status === 'pending');
    if (!item) {
      break;
    }
    const remaining = queueItems.filter((entry) => entry.status === 'pending').length - 1;
    const entry = await processQueueItem(item, queueFolder, results.length, results.length + 1 + remaining);
    if (entry === null) {
      canceled = true;
      break;
    }
    results.push(entry);
  }
  const completed = results.filter((item) => item.status === 'completed').length;
  fs.writeFileSync(path.join(queueFolder, 'queue_summary.json'), JSON.stringify({
    processed_at: new Date().toISOString(),
    total_files: results.length,
    completed,
    failed: results.length - completed,
    canceled,
    output_folder: queueFolder,
    results
  }, null, 2), 'utf-8');
  return { results, queueFolder, canceled };
}

// --- Searchable PDF -------------------------------------------------------------

function searchableCapabilities() {
  const available = process.env.MOCK_TESSERACT_MISSING !== '1';
  return {
    tesseract_available: available,
    tesseract_version: available ? '5.5.0' : null,
    tesseract_path: available ? '/mock/bin/tesseract' : null,
    languages: available ? TESSERACT_LANGUAGES : [],
    default_language: process.env.DEEPSEEK_OCR_TESSERACT_LANG || 'eng',
    install_hint: available ? null : 'Install Tesseract with your package manager. (mock)'
  };
}

// The uploaded file's bytes from a multipart body (the first file part).
function multipartFileBytes(body) {
  const start = body.indexOf('\r\n\r\n', body.indexOf('filename="'));
  if (start < 0) {
    return null;
  }
  const boundaryLine = body.subarray(0, body.indexOf('\r\n'));
  const end = body.indexOf(Buffer.concat([Buffer.from('\r\n'), boundaryLine]), start + 4);
  return end < 0 ? null : body.subarray(start + 4, end);
}

// --- Routes ---------------------------------------------------------------------

async function handleRequest(req, res) {
  if (rejectUnauthorized(req, res)) {
    return;
  }
  const pathname = new URL(req.url, `http://${HOST}:${boundPort}`).pathname;

  if (req.method === 'GET' && pathname === '/health') {
    sendJson(res, {
      status: 'ok',
      model_loaded: modelLoaded,
      model_initialized: modelLoaded,
      loading_in_progress: modelLoading,
      model_name: MODEL_NAME,
      model_revision: MODEL_REVISION,
      active_job: activeJob ? activeJob.kind : null,
      runtime_backend: 'mock',
      preferred_device: 'cpu',
      gpu_available: false,
      preferred_gpu_available: false,
      device_state: 'cpu',
      instance: process.env.MOCK_WRONG_INSTANCE === '1' ? crypto.randomUUID() : INSTANCE_ID,
      app_version: APP_VERSION
    });
    return;
  }

  if (req.method === 'GET' && pathname === '/progress') {
    sendJson(res, progressData);
    return;
  }

  if (req.method === 'GET' && pathname === '/current_page_image') {
    send(res, 200, PAGE_IMAGE_PNG, 'image/png');
    return;
  }

  if (req.method === 'GET' && pathname.startsWith('/outputs/')) {
    const filePath = resolveOutputFile(pathname);
    if (!filePath) {
      sendError(res, 404, 'not_found', 'Not found');
      return;
    }
    const contentType = CONTENT_TYPES[path.extname(filePath).toLowerCase()] || 'application/octet-stream';
    send(res, 200, fs.readFileSync(filePath), contentType);
    return;
  }

  if (req.method === 'GET' && pathname === '/model_info') {
    sendJson(res, {
      model_name: MODEL_NAME,
      model_revision: MODEL_REVISION,
      model_pinned: true,
      cache_dir: MODEL_CACHE_DIR,
      model_loaded: modelLoaded,
      gpu_available: false,
      device_state: 'cpu',
      gpu_name: null
    });
    return;
  }

  if (req.method === 'POST' && pathname === '/load_model') {
    let state;
    try {
      state = startModelLoad();
    } catch (error) {
      sendModelError(res, error);
      return;
    }
    sendJson(res, {
      success: true,
      status: state,
      message: state === 'loaded' ? 'Model already loaded' : 'Model loading started',
      model_name: MODEL_NAME,
      model_revision: MODEL_REVISION
    });
    return;
  }

  if (req.method === 'POST' && pathname === '/load_model/cancel') {
    if (!modelLoading) {
      sendError(res, 409, 'not_loading', 'No model download or load is in progress.');
      return;
    }
    loadCancelRequested = true;
    sendJson(res, { success: true, status: 'cancelling', message: 'Cancelling the model load...' });
    return;
  }

  if (req.method === 'POST' && pathname === '/ocr') {
    const body = await readBody(req);
    const job = tryBeginJob('ocr');
    if (!job) {
      sendBusy(res, 'ocr');
      return;
    }
    try {
      const bodyText = body.toString('latin1');
      logRequest('/ocr', bodyText);
      const filename = parseMultipartFilenames(bodyText)[0];
      if (!filename) {
        sendError(res, 400, 'no_file', 'No file provided');
        return;
      }
      const options = parseOcrOptions(bodyText);
      if (options.error) {
        sendError(res, 400, 'invalid_parameter', options.error);
        return;
      }
      if (!inputKind(filename)) {
        sendError(res, 400, 'unsupported_file', unsupportedFileMessage(filename));
        return;
      }
      try {
        await ensureModelLoaded();
      } catch (error) {
        sendModelError(res, error);
        return;
      }
      const override = readOcrResponseOverride(options.prompt_type);
      const rawTokens = override && typeof override.raw_tokens === 'string' ? override.raw_tokens : buildMockRawTokens();
      const isPdf = inputKind(filename) === 'pdf';
      const pageImagePath = isPdf && OUTPUT_DIR ? path.join(OUTPUT_DIR, 'pdf_pages', 'page_1.png') : '';
      log('INFO', `OCR request for ${filename} (prompt ${options.prompt_type})`);
      for (let step = 1; step <= 4; step += 1) {
        const chars = Math.round(rawTokens.length * (step / 4));
        updateProgress('processing', 'ocr', `Processing ${filename}...`, 15 + step * 20, chars, rawTokens.slice(0, chars), pageImagePath);
        await sleep(70);
      }
      printTokenStream(rawTokens);
      if (filename.includes('mock-fail') || process.env.MOCK_OCR_ERROR_MESSAGE) {
        log('ERROR', `OCR failed for ${filename}`);
        sendError(res, 500, 'ocr_failed', process.env.MOCK_OCR_ERROR_MESSAGE || 'Simulated inference failure (mock)');
        return;
      }
      // The override is part of the result, so the files on disk match the response.
      const result = { ...mockOcrResult(filename, options), ...(override || {}) };
      // Each success gets a new outputs/single_<timestamp> folder, like ocr_server.publish_single_run.
      if (OUTPUT_DIR) {
        const runDir = createRunFolder('single_');
        const figuresDir = process.env.MOCK_DOCUMENT_FIGURES_DIR;
        if (figuresDir && options.prompt_type === 'document') {
          fs.cpSync(figuresDir, path.join(runDir, 'images'), { recursive: true });
        }
        result.result_files = writeResultFiles(runDir, options.prompt_type, result);
        result.output_dir = runDir;
        result.run_folder = path.basename(runDir);
      } else {
        result.result_files = [];
      }
      log('INFO', `OCR finished for ${filename}`);
      sendJson(res, {
        status: 'success',
        success: true,
        job_id: job.id,
        prompt_type: options.prompt_type,
        boxes_image_path: null,
        requested_settings: requestedSettings(options),
        ...result
      });
    } finally {
      endJob(job);
      if (progressData.status === 'processing') {
        updateProgress('idle', '', '', 0, 0, '');
      }
    }
    return;
  }

  if (req.method === 'POST' && pathname === '/queue/add') {
    const body = await readBody(req);
    const bodyText = body.toString('latin1');
    logRequest('/queue/add', bodyText);
    const filenames = parseMultipartFilenames(bodyText);
    if (!filenames.length) {
      sendError(res, 400, 'no_file', 'No files provided');
      return;
    }
    const options = parseOcrOptions(bodyText);
    if (options.error) {
      sendError(res, 400, 'invalid_parameter', options.error);
      return;
    }

    const added = [];
    const skipped = [];
    for (const filename of filenames) {
      const kind = inputKind(filename);
      if (!kind) {
        skipped.push({ filename, reason: unsupportedFileMessage(filename), error_code: 'unsupported_file' });
        continue;
      }
      const { applied, warnings } = appliedSizes(options, kind === 'pdf');
      const item = {
        id: nextQueueId,
        filename,
        input_type: kind,
        status: 'pending',
        progress: 0,
        progress_detail: null,
        error: null,
        current_image_path: null,
        options,
        truncated: false,
        page_truncated: null,
        warnings
      };
      nextQueueId += 1;
      queueItems.push(item);
      added.push({ id: item.id, filename, input_type: kind, applied_settings: applied });
      log('INFO', `Queued ${filename}`);
    }
    if (!added.length) {
      sendError(res, 400, skipped[0].error_code, `No file was added: ${skipped[0].reason}`, {
        skipped, added: 0, queue_length: queueItems.length, queue_full: false
      });
      return;
    }
    sendJson(res, {
      status: 'success',
      success: true,
      added: added.length,
      files: added,
      skipped,
      queue_length: queueItems.length,
      queue_full: false,
      requested_settings: requestedSettings(options)
    });
    return;
  }

  if (req.method === 'GET' && pathname === '/queue/status') {
    sendJson(res, queueSummary());
    return;
  }

  if (req.method === 'POST' && pathname === '/queue/process') {
    if (queueProcessing) {
      sendError(res, 409, 'busy', 'Queue is already processing');
      return;
    }
    const job = tryBeginJob('queue');
    if (!job) {
      sendBusy(res, 'queue');
      return;
    }
    queueProcessing = true;
    queuePaused = false;
    queueCancelRequested = false;
    try {
      if (queueItems.some((item) => item.status === 'pending')) {
        try {
          await ensureModelLoaded();
        } catch (error) {
          sendModelError(res, error);
          return;
        }
      }
      const { results, queueFolder, canceled } = await processMockQueue();
      const completed = results.filter((item) => item.status === 'completed').length;
      sendJson(res, {
        status: 'success',
        success: true,
        queue_folder: queueFolder,
        completed,
        failed: results.filter((item) => item.status === 'failed').length,
        total: results.length,
        canceled,
        truncated: results.filter((item) => item.truncated).length,
        results
      });
    } finally {
      queueProcessing = false;
      queuePaused = false;
      queueCancelRequested = false;
      endJob(job);
      if (progressData.status === 'processing') {
        updateProgress('idle', '', '', 0, 0, '');
      }
    }
    return;
  }

  if (req.method === 'POST' && pathname === '/queue/clear') {
    if (queueProcessing) {
      sendError(res, 409, 'busy', 'Cannot clear queue while processing');
      return;
    }
    queueItems = [];
    updateProgress('idle', '', '', 0, 0, '');
    sendJson(res, { status: 'success', success: true, message: 'Queue cleared' });
    return;
  }

  if (req.method === 'POST' && ['/queue/pause', '/queue/resume', '/queue/cancel'].includes(pathname)) {
    if (!queueProcessing) {
      sendError(res, 409, 'not_processing', 'Queue is not processing');
      return;
    }
    if (pathname === '/queue/pause') {
      queuePaused = true;
      sendJson(res, { status: 'success', success: true, message: 'Queue paused' });
    } else if (pathname === '/queue/resume') {
      queuePaused = false;
      sendJson(res, { status: 'success', success: true, message: 'Queue resumed' });
    } else {
      queueCancelRequested = true;
      queuePaused = false;
      sendJson(res, { status: 'success', success: true, message: 'Queue cancellation requested' });
    }
    return;
  }

  if (req.method === 'POST' && pathname === '/queue/retry_failed') {
    if (queueProcessing) {
      sendError(res, 409, 'busy', 'Cannot retry while queue is processing');
      return;
    }
    let retried = 0;
    for (const item of queueItems) {
      if (item.status === 'failed') {
        retried += 1;
        Object.assign(item, { status: 'pending', progress: 0, progress_detail: null, error: null, output_dir: null,
          result_files: [] });
      }
    }
    sendJson(res, { status: 'success', success: true, retried, missing: 0, missing_items: [] });
    return;
  }

  if (req.method === 'POST' && /^\/queue\/retry\/\d+$/.test(pathname)) {
    const itemId = Number(pathname.slice('/queue/retry/'.length));
    const item = queueItems.find((entry) => entry.id === itemId);
    if (!item) {
      sendError(res, 404, 'not_found', 'Item not found');
      return;
    }
    if (item.status === 'processing' || queueProcessing) {
      sendError(res, 409, 'busy', 'Cannot retry an item while the queue is processing.');
      return;
    }
    if (!['failed', 'canceled'].includes(item.status)) {
      sendError(res, 409, 'not_retryable',
        `Only failed or canceled items can be retried; this one is ${item.status}.`, { item_status: item.status });
      return;
    }
    // Like ocr_server.reset_queue_item (the mock keeps no uploaded copies, so input_missing never happens).
    Object.assign(item, {
      status: 'pending', progress: 0, progress_detail: null, current_image_path: null, error: null,
      output_dir: null, result_files: [], truncated: false, warnings: [],
      page_truncated: item.input_type === 'pdf' ? [] : null
    });
    sendJson(res, { status: 'success', success: true, item: publicQueueItem(item) });
    return;
  }

  if (req.method === 'DELETE' && pathname.startsWith('/queue/remove/')) {
    const idText = pathname.slice('/queue/remove/'.length);
    const itemId = Number(idText);
    const idx = queueItems.findIndex((item) => item.id === itemId);
    if (idx === -1) {
      sendError(res, 404, 'not_found', 'Item not found');
      return;
    }
    if (queueItems[idx].status === 'processing') {
      sendError(res, 409, 'busy', 'Cannot remove item currently processing');
      return;
    }
    queueItems.splice(idx, 1);
    sendJson(res, { status: 'success', success: true, message: `Item ${itemId} removed` });
    return;
  }

  if (req.method === 'GET' && pathname === '/searchable_pdf/capabilities') {
    sendJson(res, searchableCapabilities());
    return;
  }

  if (req.method === 'POST' && pathname === '/searchable_pdf') {
    const body = await readBody(req);
    const bodyText = body.toString('latin1');
    const capabilities = searchableCapabilities();
    const pdfBytes = multipartFileBytes(body);
    const language = parseMultipartField(bodyText, 'language', '') || capabilities.default_language;
    if (!capabilities.tesseract_available) {
      sendError(res, 503, 'tesseract_missing', `Searchable PDF export needs Tesseract OCR. ${capabilities.install_hint}`);
      return;
    }
    const missing = language.split('+').filter((code) => !capabilities.languages.includes(code));
    if (missing.length) {
      sendError(res, 400, 'language_missing', `Tesseract has no language data for ${missing.join(', ')}. (mock)`);
      return;
    }
    if (!pdfBytes || !pdfBytes.subarray(0, 1024).includes('%PDF-')) {
      sendError(res, 400, 'pdf_invalid', 'The file is not a PDF.');
      return;
    }
    log('INFO', `Searchable PDF export (${language}, ${pdfBytes.length} bytes)`);
    send(res, 200, pdfBytes, 'application/pdf', {
      'Content-Disposition': 'attachment; filename="ocr-output-searchable.pdf"',
      'X-Text-Layer-Pages': '1',
      'X-Skipped-Text-Pages': '0',
      'X-Tesseract-Language': language
    });
    return;
  }

  if (req.method === 'GET' && pathname === '/diagnostics') {
    sendJson(res, {
      timestamp: new Date().toISOString(),
      runtime: {
        node: process.version,
        platform: process.platform
      },
      paths: {
        data_dir: DATA_DIR,
        model_cache_dir: MODEL_CACHE_DIR
      },
      model: {
        model_name: MODEL_NAME,
        model_revision: MODEL_REVISION,
        loaded: modelLoaded,
        device: 'cpu',
        last_load_error: lastLoadError
      },
      queue: queueSummary(false),
      progress: progressData,
      logs_tail: logTail.slice()
    });
    return;
  }

  sendError(res, 404, 'not_found', 'Not found');
}

const server = http.createServer((req, res) => {
  handleRequest(req, res).catch((error) => {
    log('ERROR', `Request failed: ${error.message}`);
    if (!res.headersSent) {
      sendError(res, 500, 'internal_error', error.message);
    } else {
      res.destroy();
    }
  });
});

function writeDiscoveryFile() {
  if (!DISCOVERY_FILE) {
    return;
  }
  const record = {
    schema: 1,
    url: `http://${HOST}:${boundPort}`,
    port: boundPort,
    token: API_TOKEN,
    instance: INSTANCE_ID,
    pid: process.pid,
    app_version: APP_VERSION,
    data_dir: DATA_DIR,
    started_at: new Date().toISOString()
  };
  const tempPath = path.join(path.dirname(DISCOVERY_FILE), `.${path.basename(DISCOVERY_FILE)}.${process.pid}.tmp`);
  fs.mkdirSync(path.dirname(DISCOVERY_FILE), { recursive: true });
  fs.writeFileSync(tempPath, `${JSON.stringify(record, null, 2)}\n`, { mode: 0o600 });
  fs.renameSync(tempPath, DISCOVERY_FILE);
}

// Remove the discovery file only while it still describes this instance.
function removeDiscoveryFile() {
  if (!DISCOVERY_FILE) {
    return;
  }
  try {
    const record = JSON.parse(fs.readFileSync(DISCOVERY_FILE, 'utf-8'));
    if (record.instance === INSTANCE_ID) {
      fs.rmSync(DISCOVERY_FILE, { force: true });
    }
  } catch (error) {
    // Already gone or replaced.
  }
}

function shutdown() {
  removeDiscoveryFile();
  process.exit(0);
}

function failBind(detail) {
  process.stderr.write(`DEEPSEEK_OCR_BIND_ERROR: ${detail}\n`);
  process.exit(BIND_ERROR_EXIT_CODE);
}

// True the first time a switch's marker file is seen (the file is then created).
function firstTimeFor(markerFile) {
  if (!markerFile || fs.existsSync(markerFile)) {
    return false;
  }
  fs.writeFileSync(markerFile, 'simulated\n');
  return true;
}

if (firstTimeFor(process.env.MOCK_IMPORT_ERROR_ONCE_FILE)) {
  process.stderr.write([
    'Traceback (most recent call last):',
    '  File "backend/ocr_server.py", line 14, in <module>',
    '    from flask import Flask, request, jsonify, send_file, send_from_directory',
    "ModuleNotFoundError: No module named 'flask'",
    ''
  ].join('\n'));
  process.exit(1);
}
if (firstTimeFor(process.env.MOCK_BIND_ERROR_ONCE_FILE)) {
  failBind(`listen EADDRINUSE: address already in use ${HOST}:${REQUESTED_PORT} (simulated)`);
}

server.on('error', (error) => {
  if (boundPort === null) {
    failBind(`${error.code || 'error'}: ${error.message}`);
  }
  log('ERROR', `Server error: ${error.message}`);
});
setTimeout(() => {
  server.listen({ port: REQUESTED_PORT, host: HOST, exclusive: true }, () => {
    boundPort = server.address().port;
    writeDiscoveryFile();
    log('INFO', `Mock backend listening on http://${HOST}:${boundPort}`);
  });
}, Math.max(0, Number(process.env.MOCK_STARTUP_DELAY_MS) || 0));

process.on('SIGTERM', shutdown);
process.on('SIGINT', shutdown);
if (process.env.DEEPSEEK_OCR_INSTANCE_ID) {
  // Started by the app, which holds our stdin pipe open: when the app goes
  // away without stopping us, the pipe closes and we exit too.
  process.stdin.on('end', shutdown);
  process.stdin.on('error', () => {});
  process.stdin.resume();
}
