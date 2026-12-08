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
// Its routes follow docs/backend-api.md and the real backend, which
// tests/backend/test_mock_contract.py checks scenario by scenario (status,
// error_code, the JSON shape of every answer and the files written under
// outputs/). The same validation in the same order (fields, page ranges,
// content sniffing, size limits from the same DEEPSEEK_OCR_* variables), one
// job at a time (409 busy), loading stages with download progress and cancel,
// truncation fields, result files for single OCR (outputs/single_*) and every
// queue item (outputs/queue_*/file_*), uploaded copies in the data root's
// scratch folder (kept for failed items so Retry Failed can run them again),
// pause and cancel between items and PDF pages, and searchable PDF export.
//
// Simulated (the contract test's fixtures and stub follow these; its allowlist
// names each difference that still shows in an answer):
// inference (fixed texts, see below), every PDF has MOCK_PDF_PAGES pages (3)
// for OCR, PDFs are not parsed (only their header, /Encrypt and, for
// searchable export, their /Type /Page objects), searchable export treats
// every page as having no text, the MLX base_size rule, and the runtime
// fields (runtime_backend "mock", CPU device, no torch or MLX).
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
//   MOCK_TESSERACT_FAILURE=1             searchable PDF export fails like a
//                                        crashing Tesseract (500 tesseract_failed)
//   MOCK_STARTUP_DELAY_MS=<ms>           wait this long before binding (slow start)
//   MOCK_DISCOVERY_DELAY_MS=<ms>         listen this long before writing the discovery
//                                        file (like any other program on the port)
//   MOCK_EARLY_REQUEST_LOG_FILE=<file>   append "<method> <path>" of every request that
//                                        arrives before the discovery file is written
//   MOCK_MODEL_LOAD_HOLD_FILE=<file>     model loading stays at 'loading' while
//                                        <file> exists (a stuck first load)
//   MOCK_INFERENCE_HOLD_FILE=<file>      every inference call (one per image, one
//                                        per PDF page) waits while <file> exists,
//                                        after its page is shown in /progress
//   MOCK_PDF_PAGES=<n>                   pages of every PDF for OCR (default 3)
//   MOCK_OCR_RESPONSE_FILE=<file>        JSON object keyed by prompt type; the
//                                        entry is merged into the /ocr result
//                                        (its raw_tokens are also streamed)
//   MOCK_OCR_ERROR_MESSAGE=<text>        /ocr fails (ocr_failed, HTTP 500) with
//                                        this message
//   MOCK_REQUEST_LOG_FILE=<file>         append one JSON line per /ocr and
//                                        /queue/add request with its form fields
// File names: inference fails for an upload whose name contains 'mock-fail'
// (ocr_failed, or a failed queue item), and only on its first attempt for
// 'mock-fail-once'; 'mock-truncated' comes back truncated (a PDF on its last
// page).

const crypto = require('crypto');
const fs = require('fs');
const http = require('http');
const os = require('os');
const path = require('path');

// ocr_inputs.env_int: an integer clamped to [low, high]; unset or invalid gives the default.
function envInt(name, fallback, low, high) {
  const raw = process.env[name];
  if (raw === undefined || !String(raw).trim()) {
    return fallback;
  }
  const text = String(raw).trim();
  if (!/^[+-]?\d+(?:_\d+)*$/.test(text)) {
    return fallback;
  }
  return Math.max(low, Math.min(high, parseInt(text.replace(/_/g, ''), 10)));
}

// ocr_server.parse_env_flag.
function envFlag(name, fallback) {
  const raw = process.env[name];
  if (raw === undefined) {
    return fallback;
  }
  return ['1', 'true', 'yes', 'on'].includes(String(raw).trim().toLowerCase());
}

const HOST = '127.0.0.1';
const BIND_ERROR_EXIT_CODE = 98;
const TOKEN_HEADER = 'x-deepseek-token';
const REQUESTED_PORT = Number(process.env.DEEPSEEK_OCR_PORT || process.env.MOCK_BACKEND_PORT || 0);
const API_TOKEN = (process.env.DEEPSEEK_OCR_API_TOKEN || '').trim() || crypto.randomBytes(32).toString('hex');
const INSTANCE_ID = (process.env.DEEPSEEK_OCR_INSTANCE_ID || '').trim() || crypto.randomUUID();
const APP_VERSION = (process.env.DEEPSEEK_OCR_APP_VERSION || '').trim() || null;
const DATA_DIR = process.env.DEEPSEEK_OCR_DATA_DIR || process.env.DEEPSEEK_OCR_CACHE_DIR || '';
// A standalone run without a data root keeps everything in a temporary folder that is removed at exit.
const DATA_ROOT = DATA_DIR ? path.resolve(DATA_DIR) : path.join(os.tmpdir(), `deepseek-ocr-mock-${process.pid}`);
const OUTPUT_DIR = path.join(DATA_ROOT, 'outputs');
const MODEL_CACHE_DIR = path.join(DATA_ROOT, 'models');
const SCRATCH_ROOT = path.join(DATA_ROOT, 'tmp');
const SESSION_DIR = path.join(SCRATCH_ROOT, `session-${INSTANCE_ID.replace(/[^A-Za-z0-9_-]/g, '').slice(0, 64) || 'standalone'}`);
// Only written when main names it: a standalone mock run must not touch a real profile.
const DISCOVERY_FILE = process.env.DEEPSEEK_OCR_DISCOVERY_FILE || '';
const LOG_TAIL_LIMIT = 250;
const MODEL_NAME = 'mock/deepseek-ocr';
const MODEL_REVISION = '0'.repeat(40);
const MOCK_PDF_PAGES = envInt('MOCK_PDF_PAGES', 3, 1, 10000);
const PROMPT_TYPES = ['document', 'ocr', 'free', 'figure', 'describe'];
const GROUNDING_PROMPT_TYPES = new Set(['document', 'ocr']);
const GROUNDING_TOKENS = ['<|ref|>', '<|/ref|>', '<|det|>', '<|/det|>'];
const IMAGE_EXTENSIONS = new Set(['.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp']);
const SUPPORTED_EXTENSIONS = new Set([...IMAGE_EXTENSIONS, '.pdf']);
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
const LANGUAGE_SPEC = /^[A-Za-z0-9_]+(?:\+[A-Za-z0-9_]+)*$/;
const INFERENCE_FAILURE = 'Simulated inference failure (mock)';
const RETRYABLE_QUEUE_STATUSES = Object.freeze(['failed', 'canceled']);
const INPUT_MISSING = 'The uploaded copy of this file is no longer available. Remove it and add the file again.';
// Pillow refuses an image past twice Image.MAX_IMAGE_PIXELS (which the backend sets to its own limit) before
// reading its size.
const PILLOW_BOMB_FACTOR = 2;

// Limits, from the same variables as the backend (ocr_server.py).
const MAX_UPLOAD_MB = envInt('DEEPSEEK_OCR_MAX_UPLOAD_MB', 512, 1, 16384);
const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;
const UPSTREAM_MAX_NEW_TOKENS = 8192;
const IMAGE_MAX_NEW_TOKENS = envInt(
  process.env.DEEPSEEK_OCR_MAX_NEW_TOKENS ? 'DEEPSEEK_OCR_MAX_NEW_TOKENS' : 'DEEPSEEK_OCR_MAX_NEW_TOKENS_OTHER',
  4096, 256, UPSTREAM_MAX_NEW_TOKENS);
const PDF_MAX_NEW_TOKENS = envInt('DEEPSEEK_OCR_PDF_MAX_NEW_TOKENS', 4096, 256, UPSTREAM_MAX_NEW_TOKENS);
const PDF_FAST_MODE = envFlag('DEEPSEEK_OCR_PDF_FAST_MODE', true);
const PDF_RENDER_DPI = envInt('DEEPSEEK_OCR_PDF_RENDER_DPI', 144, 72, 600);
const PDF_MIN_RENDER_SIDE = envInt('DEEPSEEK_OCR_PDF_MIN_SIDE', 1024, 512, 4096);
const PDF_MAX_RENDER_SIDE = Math.max(PDF_MIN_RENDER_SIDE, envInt('DEEPSEEK_OCR_PDF_MAX_SIDE', 2000, 512, 8192));
const PDF_FAST_MAX_RENDER_SIDE = Math.min(PDF_MAX_RENDER_SIDE, Math.max(PDF_MIN_RENDER_SIDE, 1400));
const PDF_MAX_PAGES = envInt('DEEPSEEK_OCR_PDF_MAX_PAGES', 500, 1, 10000);
const MAX_IMAGE_PIXELS = envInt('DEEPSEEK_OCR_MAX_IMAGE_PIXELS', 100000000, 1000000, 1000000000);
const MAX_MODEL_IMAGE_SIDE = envInt('DEEPSEEK_OCR_MAX_IMAGE_SIDE', 4096, 1024, 16384);
const MAX_QUEUE_ITEMS = envInt('DEEPSEEK_OCR_MAX_QUEUE_ITEMS', 1000, 1, 100000);
const MAX_QUEUE_MB = envInt('DEEPSEEK_OCR_MAX_QUEUE_MB', 8192, 16, 1048576);
const MAX_QUEUE_BYTES = MAX_QUEUE_MB * 1024 * 1024;
const SEARCHABLE_PDF_MAX_PAGES = envInt('DEEPSEEK_OCR_SEARCHABLE_PDF_MAX_PAGES', 500, 1, 10000);

// 1x1 PNG: every rendered PDF page.
const PAGE_IMAGE_PNG = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAFhQJ/lQ1xXwAAAABJRU5ErkJggg==',
  'base64'
);
// What Flask's send_file (Python's mimetypes) sends for the files the backend writes.
const CONTENT_TYPES = {
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.gif': 'image/gif',
  '.bmp': 'image/bmp',
  '.webp': 'image/webp',
  '.md': 'text/markdown; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
  '.json': 'application/json',
  '.pdf': 'application/pdf'
};

let boundPort = null;
// Set once the discovery file names this instance (MOCK_DISCOVERY_DELAY_MS).
let discoveryWritten = false;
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
let sessionReady = false;
const failedOnce = new Set();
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

class InputError extends Error {
  constructor(message, errorCode = 'invalid_input', status = 400) {
    super(message);
    this.errorCode = errorCode;
    this.status = status;
  }
}

class QueueFullError extends InputError {
  constructor(message) {
    super(message, 'too_large', 413);
  }
}

class ModelLoadError extends Error {
  constructor(errorCode, message) {
    super(message);
    this.errorCode = errorCode;
  }
}

function nowSeconds() {
  return Date.now() / 1000;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// Python's datetime.now().astimezone().isoformat(): local time with its UTC offset.
function localIsoString(date = new Date()) {
  const pad = (value, width = 2) => String(Math.abs(value)).padStart(width, '0');
  const offset = -date.getTimezoneOffset();
  const sign = offset >= 0 ? '+' : '-';
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(date.getHours())}:`
    + `${pad(date.getMinutes())}:${pad(date.getSeconds())}.${pad(date.getMilliseconds(), 3)}000`
    + `${sign}${pad(Math.floor(Math.abs(offset) / 60))}:${pad(Math.abs(offset) % 60)}`;
}

// repr() of a Python str, None, bool or number, for messages that quote a value like the backend does.
function pyRepr(value) {
  if (value === null || value === undefined) {
    return 'None';
  }
  if (typeof value === 'boolean') {
    return value ? 'True' : 'False';
  }
  if (typeof value === 'number') {
    return String(value);
  }
  if (typeof value !== 'string') {
    return JSON.stringify(value);
  }
  const quote = value.includes("'") && !value.includes('"') ? '"' : "'";
  let body = '';
  for (const char of value) {
    if (char === '\\') {
      body += '\\\\';
    } else if (char === quote) {
      body += `\\${quote}`;
    } else if (char === '\n') {
      body += '\\n';
    } else if (char === '\r') {
      body += '\\r';
    } else if (char === '\t') {
      body += '\\t';
    } else if (char < ' ' || char === '\x7f') {
      body += `\\x${char.charCodeAt(0).toString(16).padStart(2, '0')}`;
    } else {
      body += char;
    }
  }
  return `${quote}${body}${quote}`;
}

// Python's round(): halves go to the even neighbour.
function pyRound(value) {
  const floor = Math.floor(value);
  const fraction = value - floor;
  if (fraction === 0.5) {
    return floor % 2 === 0 ? floor : floor + 1;
  }
  return Math.round(value);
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

// ocr_server.update_progress. extra: optional fields (error_code, error, download_*), only while they apply.
// The page image stays while a job runs, until a new one is given.
function updateProgress(status, stage = '', message = '', progressPercent = 0, charsGenerated = 0, rawTokenStream = '', currentPageImage = '', extra = {}) {
  let pageImage = '';
  if (currentPageImage) {
    pageImage = currentPageImage;
  } else if (['ocr', 'queue'].includes(stage) && status === 'processing') {
    pageImage = progressData.current_page_image;
  }
  progressData = {
    status,
    stage,
    message,
    progress_percent: Math.max(0, Math.min(100, Math.round(progressPercent))),
    chars_generated: charsGenerated,
    raw_token_stream: rawTokenStream,
    current_page_image: pageImage,
    job_id: activeJob ? activeJob.id : null,
    job_kind: activeJob ? activeJob.kind : null,
    timestamp: nowSeconds(),
    ...extra
  };
}

// --- Requests ---------------------------------------------------------------------

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on('data', (chunk) => chunks.push(chunk));
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

// werkzeug's unquoting of a quoted header parameter (see tests/unit/multipart-filenames.test.js).
function unquoteParameter(value) {
  return value.replace(/\\\\/g, '\\').replace(/\\"/g, '"').replace(/%22/g, '"');
}

// { fields: {name: first value}, files: [{field, filename, data}] } of a multipart/form-data body.
function parseMultipart(body, contentType) {
  const form = { fields: {}, files: [] };
  const match = /boundary=(?:"([^"]+)"|([^;\s]+))/i.exec(contentType || '');
  if (!match || !/^multipart\/form-data/i.test(contentType || '')) {
    return form;
  }
  const delimiter = Buffer.from(`--${match[1] || match[2]}`);
  let start = body.indexOf(delimiter);
  while (start !== -1) {
    const afterDelimiter = start + delimiter.length;
    if (body.subarray(afterDelimiter, afterDelimiter + 2).toString('latin1') === '--') {
      break;
    }
    const next = body.indexOf(delimiter, afterDelimiter);
    if (next === -1) {
      break;
    }
    // Skip the CRLF after the delimiter; drop the CRLF before the next one.
    const part = body.subarray(afterDelimiter + 2, next - 2);
    const headerEnd = part.indexOf('\r\n\r\n');
    if (headerEnd !== -1) {
      const headers = part.subarray(0, headerEnd).toString('utf8');
      const disposition = /^content-disposition:(.*)$/im.exec(headers)?.[1] || '';
      const nameMatch = /(?:^|;)\s*name="((?:[^"\\]|\\.)*)"/i.exec(disposition);
      const filenameMatch = /(?:^|;)\s*filename="((?:[^"\\]|\\.)*)"/i.exec(disposition);
      const field = nameMatch ? unquoteParameter(nameMatch[1]) : '';
      const data = part.subarray(headerEnd + 4);
      if (filenameMatch) {
        form.files.push({ field, filename: unquoteParameter(filenameMatch[1]), data });
      } else if (field && !Object.prototype.hasOwnProperty.call(form.fields, field)) {
        form.fields[field] = data.toString('utf8');
      }
    }
    start = next;
  }
  return form;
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

function logRequest(route, form) {
  const filePath = process.env.MOCK_REQUEST_LOG_FILE;
  if (!filePath) {
    return;
  }
  const field = (name) => (Object.prototype.hasOwnProperty.call(form.fields, name) ? form.fields[name].trim() : null);
  const record = {
    route,
    filenames: form.files.map((file) => file.filename),
    prompt_type: field('prompt_type'),
    base_size: field('base_size'),
    image_size: field('image_size'),
    crop_mode: field('crop_mode'),
    pdf_page_range: field('pdf_page_range') || null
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

// --- Scratch space (scratch_dirs.ScratchSpace) ------------------------------------

function ensureSession() {
  if (sessionReady && fs.existsSync(SESSION_DIR)) {
    return SESSION_DIR;
  }
  fs.mkdirSync(SCRATCH_ROOT, { recursive: true });
  const marker = path.join(SCRATCH_ROOT, '.deepseek-ocr-scratch');
  if (!fs.existsSync(marker)) {
    fs.writeFileSync(marker, 'Scratch space of the DeepSeek OCR backend. Session folders here are removed automatically.\n');
  }
  fs.mkdirSync(SESSION_DIR, { recursive: true });
  fs.writeFileSync(path.join(SESSION_DIR, 'owner.json'), JSON.stringify({ pid: process.pid, created_at: nowSeconds() }));
  sessionReady = true;
  return SESSION_DIR;
}

function makeRequestDir(prefix) {
  return fs.mkdtempSync(path.join(ensureSession(), `${prefix}-`));
}

function scratchSubdir(name) {
  const folder = path.join(ensureSession(), name);
  fs.mkdirSync(folder, { recursive: true });
  return folder;
}

// fs.rmSync never follows a link: a linked folder is unlinked, not emptied.
function removeDirQuietly(folder) {
  if (!folder) {
    return;
  }
  try {
    fs.rmSync(folder, { recursive: true, force: true });
  } catch (error) {
    // Best effort, like scratch_dirs.remove_dir_quietly.
  }
}

function removeSession() {
  removeDirQuietly(SESSION_DIR);
  sessionReady = false;
  if (!DATA_DIR) {
    removeDirQuietly(DATA_ROOT);
  }
}

// --- Inputs (ocr_inputs.py) ----------------------------------------------------------

// Python's os.path.splitext on a base name: leading dots never start an extension.
function splitExtension(base) {
  const dot = base.lastIndexOf('.');
  if (dot > 0) {
    for (let index = 0; index < dot; index += 1) {
      if (base[index] !== '.') {
        return [base.slice(0, dot), base.slice(dot)];
      }
    }
  }
  return [base, ''];
}

function baseName(filename) {
  const text = String(filename || '').replace(/\\/g, '/');
  return text.slice(text.lastIndexOf('/') + 1);
}

function fileExtension(filename) {
  return splitExtension(String(filename || '').slice(String(filename || '').lastIndexOf('/') + 1))[1].toLowerCase();
}

function optionalText(value) {
  const text = value === undefined || value === null ? '' : String(value).trim();
  return text || null;
}

const UNSAFE_NAME_CHARS = /[<>:"/\\|?*\x00-\x1f\x7f]/g;
const WINDOWS_RESERVED = new Set(['CON', 'PRN', 'AUX', 'NUL',
  ...Array.from({ length: 9 }, (_, index) => `COM${index + 1}`),
  ...Array.from({ length: 9 }, (_, index) => `LPT${index + 1}`)]);

// ocr_inputs.safe_output_stem: a short, portable folder-name stem for an input file name.
function safeOutputStem(filename, maxBytes = 48) {
  const base = baseName(filename);
  let [stem] = splitExtension(base);
  if (stem === base && base.startsWith('.') && !base.slice(1).includes('.')) {
    stem = '';
  }
  stem = stem.normalize('NFC');
  let cleaned = '';
  let bytes = 0;
  for (const char of stem.replace(UNSAFE_NAME_CHARS, '_')) {
    const size = Buffer.byteLength(char, 'utf8');
    if (bytes + size > maxBytes) {
      break;
    }
    cleaned += char;
    bytes += size;
  }
  cleaned = cleaned.replace(/^[ .]+|[ .]+$/g, '');
  if (WINDOWS_RESERVED.has(cleaned.split('.')[0].toUpperCase())) {
    cleaned = `_${cleaned}`;
  }
  if (!cleaned) {
    return 'file';
  }
  // ocr_inputs.safe_output_stem: a dot left in the stem gets the hash too, so the
  // folder never ends in an extension (macOS opens 'file_001_Invoice.app' as an app).
  if (cleaned !== stem || cleaned.includes('.')) {
    cleaned = `${cleaned}_${crypto.createHash('sha1').update(base, 'utf8').digest('hex').slice(0, 8)}`;
  }
  return cleaned;
}

function parseBool(value, fallback) {
  if (value === undefined || value === null || !String(value).trim()) {
    return fallback;
  }
  const text = String(value).trim().toLowerCase();
  if (['1', 'true', 'yes', 'on'].includes(text)) {
    return true;
  }
  if (['0', 'false', 'no', 'off'].includes(text)) {
    return false;
  }
  throw new InputError(`Invalid boolean value ${pyRepr(value)}.`, 'invalid_parameter');
}

function parseSize(value, fallback, name) {
  if (value === undefined || value === null || !String(value).trim()) {
    return fallback;
  }
  const text = String(value).trim();
  if (!/^[+-]?\d+(?:_\d+)*$/.test(text)) {
    throw new InputError(`${name} must be a whole number, got ${pyRepr(value)}.`, 'invalid_parameter');
  }
  const number = parseInt(text.replace(/_/g, ''), 10);
  if (number < 64 || number > 8192) {
    throw new InputError(`${name} must be between 64 and 8192, got ${number}.`, 'invalid_parameter');
  }
  return number;
}

// pdf_tools.validate_page_range_syntax.
function validatePageRangeSyntax(text) {
  const isNumber = (value) => /^\d+$/.test(value) && parseInt(value, 10) >= 1;
  for (const token of String(text || '').trim().split(',')) {
    const part = token.trim();
    if (!part) {
      continue;
    }
    if (part.includes('-')) {
      const dash = part.indexOf('-');
      const startText = part.slice(0, dash).trim();
      const endText = part.slice(dash + 1).trim();
      if (!startText && !endText) {
        throw new Error(`Invalid page range token: "${part}"`);
      }
      if (startText && !isNumber(startText)) {
        throw new Error(`Invalid page number: "${startText}"`);
      }
      if (endText && !isNumber(endText)) {
        throw new Error(`Invalid page number: "${endText}"`);
      }
      if (startText && endText && parseInt(startText, 10) > parseInt(endText, 10)) {
        throw new Error(`Invalid page range token: "${part}"`);
      }
    } else if (!isNumber(part)) {
      throw new Error(`Invalid page number: "${part}"`);
    }
  }
}

// pdf_tools.parse_page_range: sorted unique pages within 1..pageCount.
function parsePageRange(text, pageCount) {
  const trimmed = String(text || '').trim();
  if (!trimmed) {
    return Array.from({ length: pageCount }, (_, index) => index + 1);
  }
  const selected = new Set();
  const page = (value) => {
    if (value < 1 || value > pageCount) {
      throw new Error(`Page ${value} is out of range (1-${pageCount})`);
    }
    selected.add(value);
  };
  for (const token of trimmed.split(',')) {
    const part = token.trim();
    if (!part) {
      continue;
    }
    if (part.includes('-')) {
      const dash = part.indexOf('-');
      const startText = part.slice(0, dash).trim();
      const endText = part.slice(dash + 1).trim();
      const start = startText ? parseInt(startText, 10) : 1;
      const end = endText ? parseInt(endText, 10) : pageCount;
      if (start > end) {
        throw new Error(`Invalid page range token: "${part}"`);
      }
      for (let number = start; number <= end; number += 1) {
        page(number);
      }
    } else {
      page(parseInt(part, 10));
    }
  }
  if (!selected.size) {
    throw new Error('No pages selected from page range.');
  }
  return [...selected].sort((a, b) => a - b);
}

// ocr_server.parse_ocr_options: validated options from the form, or InputError.
function parseOcrOptions(fields) {
  const promptType = String(fields.prompt_type || 'document').trim().toLowerCase();
  if (!PROMPT_TYPES.includes(promptType)) {
    throw new InputError(`Unknown prompt_type ${pyRepr(promptType)}; use one of: ${PROMPT_TYPES.join(', ')}.`,
      'invalid_parameter');
  }
  const pageRange = optionalText(fields.pdf_page_range);
  if (pageRange) {
    try {
      validatePageRangeSyntax(pageRange);
    } catch (error) {
      throw new InputError(error.message, 'invalid_parameter');
    }
  }
  return {
    prompt_type: promptType,
    base_size: parseSize(fields.base_size, 1024, 'base_size'),
    image_size: parseSize(fields.image_size, 768, 'image_size'),
    crop_mode: parseBool(fields.crop_mode, true),
    pdf_page_range: pageRange
  };
}

function requestedSettings(options) {
  return { base_size: options.base_size, image_size: options.image_size, crop_mode: options.crop_mode };
}

// Width and height from an image header, or null when the bytes are not a PNG, JPEG, GIF, BMP or WebP.
function sniffImage(bytes) {
  try {
    if (bytes.length >= 24 && bytes.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))
      && bytes.toString('latin1', 12, 16) === 'IHDR') {
      return { width: bytes.readUInt32BE(16), height: bytes.readUInt32BE(20) };
    }
    if (bytes.length >= 10 && ['GIF87a', 'GIF89a'].includes(bytes.toString('latin1', 0, 6))) {
      return { width: bytes.readUInt16LE(6), height: bytes.readUInt16LE(8) };
    }
    if (bytes.length >= 26 && bytes.toString('latin1', 0, 2) === 'BM') {
      if (bytes.readUInt32LE(14) === 12) {
        return { width: bytes.readUInt16LE(18), height: bytes.readUInt16LE(20) };
      }
      return { width: bytes.readInt32LE(18), height: Math.abs(bytes.readInt32LE(22)) };
    }
    if (bytes.length >= 4 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
      let offset = 2;
      while (offset + 9 < bytes.length) {
        if (bytes[offset] !== 0xff) {
          offset += 1;
          continue;
        }
        const marker = bytes[offset + 1];
        if (marker >= 0xc0 && marker <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(marker)) {
          return { width: bytes.readUInt16BE(offset + 7), height: bytes.readUInt16BE(offset + 5) };
        }
        offset += 2 + bytes.readUInt16BE(offset + 2);
      }
      return null;
    }
    if (bytes.length >= 30 && bytes.toString('latin1', 0, 4) === 'RIFF' && bytes.toString('latin1', 8, 12) === 'WEBP') {
      const chunk = bytes.toString('latin1', 12, 16);
      if (chunk === 'VP8 ') {
        return { width: bytes.readUInt16LE(26) & 0x3fff, height: bytes.readUInt16LE(28) & 0x3fff };
      }
      if (chunk === 'VP8L') {
        const [b0, b1, b2, b3] = bytes.subarray(21, 25);
        return { width: 1 + (((b1 & 0x3f) << 8) | b0), height: 1 + (((b3 & 0x0f) << 10) | (b2 << 2) | ((b1 & 0xc0) >> 6)) };
      }
      if (chunk === 'VP8X') {
        return { width: 1 + bytes.readUIntLE(24, 3), height: 1 + bytes.readUIntLE(27, 3) };
      }
    }
  } catch (error) {
    return null;
  }
  return null;
}

function tooManyPixelsError(width, height) {
  const size = width && height ? `${width}x${height} pixels; ` : '';
  return new InputError(`The image is too large (${size}the limit is ${Math.floor(MAX_IMAGE_PIXELS / 1000000)} megapixels).`,
    'too_large', 413);
}

// ocr_inputs.sniff_image_format: the image's size, null when it is not an allowed image, InputError when too large.
function sniffImageFormat(bytes) {
  const image = sniffImage(bytes);
  if (!image || image.width <= 0 || image.height <= 0) {
    return null;
  }
  const pixels = image.width * image.height;
  if (pixels > MAX_IMAGE_PIXELS * PILLOW_BOMB_FACTOR) {
    throw tooManyPixelsError();
  }
  if (pixels > MAX_IMAGE_PIXELS) {
    throw tooManyPixelsError(image.width, image.height);
  }
  return image;
}

function hasPdfHeader(bytes) {
  return bytes.subarray(0, 1024).includes('%PDF-');
}

// ocr_inputs.detect_input_kind: 'pdf' or 'image', decided by content.
function detectInputKind(inputPath, filename) {
  const extension = fileExtension(baseName(filename));
  if (extension && !SUPPORTED_EXTENSIONS.has(extension)) {
    throw new InputError(`Unsupported file type "${extension}". Supported: PDF, PNG, JPEG, GIF, BMP and WebP.`,
      'unsupported_file');
  }
  const bytes = fs.readFileSync(inputPath);
  if (!bytes.length) {
    throw new InputError('The file is empty.', 'unsupported_file');
  }
  const isPdf = hasPdfHeader(bytes);
  if (extension === '.pdf' || (!extension && isPdf)) {
    if (!isPdf) {
      throw new InputError('The file is not a valid PDF (it has no %PDF- header).', 'pdf_invalid');
    }
    return 'pdf';
  }
  if (!sniffImageFormat(bytes)) {
    if (isPdf) {
      throw new InputError('The file is a PDF but its name does not end in .pdf.', 'unsupported_file');
    }
    throw new InputError('Unsupported or corrupt image. Supported: PNG, JPEG, GIF, BMP and WebP.', 'unsupported_file');
  }
  return 'image';
}

// Simulated PDFium: the page count of a PDF for OCR (every PDF has MOCK_PDF_PAGES pages).
function pdfPageCount(inputPath) {
  if (fs.readFileSync(inputPath).includes('/Encrypt')) {
    throw new InputError('The PDF is password-protected. Remove the password and try again.', 'pdf_invalid');
  }
  return MOCK_PDF_PAGES;
}

// ocr_server.select_pdf_pages: [source page count, selected pages].
function selectPdfPages(inputPath, pageRange) {
  const pageCount = pdfPageCount(inputPath);
  let pages;
  try {
    pages = parsePageRange(pageRange, pageCount);
  } catch (error) {
    throw new InputError(error.message, 'invalid_parameter');
  }
  if (pages.length > PDF_MAX_PAGES) {
    throw new InputError(`${pages.length} pages selected; the limit is ${PDF_MAX_PAGES} per file `
      + '(DEEPSEEK_OCR_PDF_MAX_PAGES). Choose a page range.', 'too_large', 413);
  }
  return [pageCount, pages];
}

// ocr_server.save_upload: the upload under a fixed name (the user's file name never becomes a path).
function saveUpload(upload, targetDir) {
  fs.mkdirSync(targetDir, { recursive: true });
  const extension = fileExtension(baseName(upload.filename));
  const target = path.join(targetDir, `input${SUPPORTED_EXTENSIONS.has(extension) ? extension : ''}`);
  fs.writeFileSync(target, upload.data);
  return target;
}

// ocr_server.applied_sizes_for: the encodable views (OCR-2 rules) and notes on every change.
function appliedSizes(options, isPdf) {
  if (isPdf && PDF_FAST_MODE) {
    const notes = [];
    if (options.crop_mode || options.base_size !== 1024) {
      notes.push('PDF fast mode: each page is read as one 1024 px view with Crop mode off '
        + '(DEEPSEEK_OCR_PDF_FAST_MODE=0 uses your settings).');
    }
    return { applied: { base_size: 1024, image_size: 1024, crop_mode: false }, notes };
  }
  const applied = options.crop_mode
    ? { base_size: options.base_size <= 768 ? 768 : 1024, image_size: 768, crop_mode: true }
    : { base_size: 1024, image_size: 1024, crop_mode: false };
  const changes = [];
  if (applied.base_size !== options.base_size) {
    changes.push(`base_size ${options.base_size} -> ${applied.base_size}`);
  }
  if (applied.image_size !== options.image_size) {
    changes.push(`image_size ${options.image_size} -> ${applied.image_size}`);
  }
  return { applied, notes: changes.length ? [`Adjusted to sizes the model can encode: ${changes.join(', ')}.`] : [] };
}

function truncationWarning(tokenCap, pageLabel) {
  const where = pageLabel === undefined ? 'The output' : `Page ${pageLabel}`;
  return `${where} reached the ${tokenCap}-token limit, so its text may be incomplete `
    + '(raise DEEPSEEK_OCR_MAX_NEW_TOKENS or DEEPSEEK_OCR_PDF_MAX_NEW_TOKENS).';
}

function estimateStreamProgress(chars) {
  if (chars <= 0) {
    return 8;
  }
  return Math.min(92, 8 + Math.floor(84 * (1 - Math.exp(-chars / 900))));
}

// --- Simulated inference and results -------------------------------------------------

function groundedTokens() {
  return [
    '<|ref|>title<|/ref|><|det|>[[70, 70, 930, 180]]<|/det|>DeepSeek OCR Mock',
    '<|ref|>text<|/ref|><|det|>[[90, 230, 910, 380]]<|/det|>This is a synthetic OCR response for end-to-end testing.'
  ].join('\n');
}

// What the model writes: grounding tokens for the grounding prompts, plain text for the others.
function modelText(promptType, override) {
  if (override && typeof override.raw_tokens === 'string') {
    return override.raw_tokens;
  }
  return GROUNDING_PROMPT_TYPES.has(promptType) ? groundedTokens() : 'Mock plain-text OCR output for image input.';
}

function containsGroundingTokens(text) {
  return Boolean(text) && GROUNDING_TOKENS.some((token) => text.includes(token));
}

function isTruncatedName(filename) {
  return String(filename).includes('mock-truncated');
}

// Why inference fails for this upload ('mock-fail', or 'mock-fail-once' on its first attempt), or null.
function inferenceFailure(filename, onceKey) {
  const name = String(filename);
  if (name.includes('mock-fail-once')) {
    if (failedOnce.has(onceKey)) {
      return null;
    }
    failedOnce.add(onceKey);
    return INFERENCE_FAILURE;
  }
  return name.includes('mock-fail') ? INFERENCE_FAILURE : null;
}

// One model call: waits while MOCK_INFERENCE_HOLD_FILE exists, then fails at once or streams text through onText
// and answers.
async function runInference(text, { onText, failure, steps = 4, stepMs = 70 }) {
  await holdWhileMarkerExists(process.env.MOCK_INFERENCE_HOLD_FILE, () => {});
  if (failure) {
    await sleep(stepMs);
    throw new Error(failure);
  }
  for (let step = 1; step <= steps; step += 1) {
    if (onText) {
      onText(text.slice(0, Math.round(text.length * (step / steps))));
    }
    await sleep(stepMs);
  }
  printTokenStream(text);
  return { text, generatedTokens: Math.max(1, Math.round(text.length / 4)) };
}

// ocr_postprocess.clear_result_files.
function clearResultFiles(outputDir) {
  for (const name of ['result.txt', 'result.mmd', 'raw_tokens.txt', 'result_with_boxes.jpg']) {
    fs.rmSync(path.join(outputDir, name), { force: true });
  }
  const imagesDir = path.join(outputDir, 'images');
  if (fs.lstatSync(imagesDir, { throwIfNoEntry: false })?.isDirectory()) {
    for (const entry of fs.readdirSync(imagesDir, { withFileTypes: true })) {
      if (entry.isFile()) {
        fs.rmSync(path.join(imagesDir, entry.name), { force: true });
      }
    }
  }
}

// ocr_postprocess.write_result_files: result.mmd (document) or result.txt, plus raw_tokens.txt for the grounding
// prompts when there are tokens; returns the file names.
function writeResultFiles(outputDir, promptType, text, rawTokens) {
  fs.mkdirSync(outputDir, { recursive: true });
  const name = promptType === 'document' ? 'result.mmd' : 'result.txt';
  fs.writeFileSync(path.join(outputDir, name), text || '', 'utf-8');
  const written = [name];
  if (rawTokens && GROUNDING_PROMPT_TYPES.has(promptType)) {
    fs.writeFileSync(path.join(outputDir, 'raw_tokens.txt'), rawTokens, 'utf-8');
    written.push('raw_tokens.txt');
  }
  return written;
}

// MOCK_DOCUMENT_FIGURES_DIR: the run's figures, copied into images/ (document prompt only).
function saveFigures(outputDir, promptType) {
  const figuresDir = process.env.MOCK_DOCUMENT_FIGURES_DIR;
  if (!figuresDir || promptType !== 'document') {
    return [];
  }
  fs.cpSync(figuresDir, path.join(outputDir, 'images'), { recursive: true });
  return fs.readdirSync(figuresDir, { withFileTypes: true })
    .filter((entry) => entry.isFile())
    .map((entry) => `images/${entry.name}`)
    .sort();
}

// The image's own warnings (ocr_inputs.normalize_image): a downscale past DEEPSEEK_OCR_MAX_IMAGE_SIDE.
function normalizeImageWarnings(inputPath) {
  const image = sniffImage(fs.readFileSync(inputPath));
  if (!image) {
    throw new InputError('Unsupported or corrupt image: cannot identify image file', 'unsupported_file');
  }
  if (image.width * image.height > MAX_IMAGE_PIXELS) {
    throw tooManyPixelsError(image.width, image.height);
  }
  const longest = Math.max(image.width, image.height);
  if (longest <= MAX_MODEL_IMAGE_SIDE) {
    return [];
  }
  const scale = MAX_MODEL_IMAGE_SIDE / longest;
  const width = Math.max(1, pyRound(image.width * scale));
  const height = Math.max(1, pyRound(image.height * scale));
  return [`The image was downscaled from ${image.width}x${image.height} to ${width}x${height} pixels.`];
}

// ocr_server.ocr_image_file: OCR one image; writes the result files into outputDir.
async function ocrImageFile(inputPath, filename, options, { outputDir, onText, failure, override = null, steps, stepMs }) {
  const imageWarnings = normalizeImageWarnings(inputPath);
  const { applied, notes } = appliedSizes(options, false);
  const truncated = isTruncatedName(filename);
  const inference = await runInference(modelText(options.prompt_type, override), { onText, failure, steps, stepMs });
  clearResultFiles(outputDir);
  let text;
  if (options.prompt_type === 'document') {
    text = readDocumentMarkdownOverride() ?? '# Mock OCR Output\n\nThis is a mock markdown OCR result.';
  } else if (options.prompt_type === 'ocr') {
    text = 'Mock plain-text OCR output for image input.';
  } else {
    text = inference.text;
  }
  const warnings = [...imageWarnings, ...notes];
  if (truncated) {
    warnings.push(truncationWarning(IMAGE_MAX_NEW_TOKENS));
  }
  // The override is part of the result, so the files on disk match the response.
  const result = {
    result: text,
    raw_tokens: containsGroundingTokens(inference.text) ? inference.text : null,
    is_pdf: false,
    truncated,
    warnings,
    figures: saveFigures(outputDir, options.prompt_type),
    result_files: [],
    generated_tokens: inference.generatedTokens,
    applied_settings: { ...applied, max_new_tokens: IMAGE_MAX_NEW_TOKENS },
    ...(override || {})
  };
  result.result_files = writeResultFiles(outputDir, options.prompt_type, result.result, result.raw_tokens);
  return result;
}

// ocr_server.ocr_pdf_file: OCR the selected pages one at a time. onPage(index, number, total, imagePath) runs
// before each page; shouldStop() (async) is checked before each page. A stopped run writes no files.
async function ocrPdfFile(inputPath, filename, options, { outputDir, workDir, onPage, onText, shouldStop, failure, override = null, steps, stepMs }) {
  const [sourcePageCount, pages] = selectPdfPages(inputPath, options.pdf_page_range);
  const { applied, notes } = appliedSizes(options, true);
  const pagesDir = path.join(workDir, 'pages');
  const pageTexts = [];
  const pageRawTokens = [];
  const pageTruncated = [];
  const generatedTokens = [];
  const warnings = [...notes];
  let stopped = false;
  let previousImage = null;
  for (let index = 0; index < pages.length; index += 1) {
    if (shouldStop && await shouldStop()) {
      stopped = true;
      break;
    }
    const number = pages[index];
    fs.mkdirSync(pagesDir, { recursive: true });
    const pageImage = path.join(pagesDir, `page_${String(number).padStart(4, '0')}.png`);
    fs.writeFileSync(pageImage, PAGE_IMAGE_PNG);
    if (previousImage) {
      fs.rmSync(previousImage, { force: true });
    }
    previousImage = pageImage;
    if (onPage) {
      onPage(index, number, pages.length, pageImage);
    }
    const inference = await runInference(modelText(options.prompt_type, override),
      { onText, failure: index === 0 ? failure : null, steps, stepMs });
    if (index === 0) {
      clearResultFiles(outputDir);
    }
    const truncated = isTruncatedName(filename) && index === pages.length - 1;
    pageTexts.push(`Mock PDF OCR output page ${number}.`);
    pageRawTokens.push(containsGroundingTokens(inference.text) ? inference.text : null);
    pageTruncated.push(truncated);
    generatedTokens.push(inference.generatedTokens);
    if (truncated) {
      warnings.push(truncationWarning(PDF_MAX_NEW_TOKENS, number));
    }
  }
  const processed = pages.slice(0, pageTexts.length);
  // Pages joined like ocr_postprocess.combine_page_texts and combine_page_raw_tokens.
  let combined = options.prompt_type === 'document'
    ? processed.map((label, index) => `## Page ${label}\n\n${pageTexts[index]}`).join('\n\n')
    : processed.map((label, index) => `--- Page ${label} ---\n${pageTexts[index]}`).join('\n\n');
  if (options.prompt_type === 'document') {
    combined = readDocumentMarkdownOverride() ?? combined;
  }
  const combinedRaw = pageRawTokens.some(Boolean)
    ? processed.map((label, index) => `--- Page ${label} ---\n${(pageRawTokens[index] || '').trim()}`).join('\n\n')
    : null;
  const result = {
    result: combined,
    // null for PDFs: per-page tokens are in page_raw_tokens; raw_tokens.txt holds all pages.
    raw_tokens: null,
    is_pdf: true,
    stopped,
    page_count: processed.length,
    source_page_count: sourcePageCount,
    page_labels: processed,
    page_texts: pageTexts,
    page_raw_tokens: pageRawTokens,
    page_truncated: pageTruncated,
    truncated: pageTruncated.some(Boolean),
    warnings,
    figures: stopped ? [] : saveFigures(outputDir, options.prompt_type),
    result_files: [],
    generated_tokens: generatedTokens,
    applied_settings: {
      ...applied,
      max_new_tokens: PDF_MAX_NEW_TOKENS,
      render_dpi: PDF_RENDER_DPI,
      render_max_side: PDF_FAST_MODE ? PDF_FAST_MAX_RENDER_SIDE : PDF_MAX_RENDER_SIDE,
      pdf_fast_mode: PDF_FAST_MODE
    },
    ...(override || {})
  };
  if (!stopped) {
    result.result_files = writeResultFiles(outputDir, options.prompt_type, result.result, combinedRaw);
  }
  return result;
}

// <prefix>YYYYmmdd_HHMMSS_fff (local time), with _1, _2, ... when the name is taken:
// queue_ for a queue run, single_ for one /ocr request, as in ocr_server.create_run_folder.
function createRunFolder(prefix) {
  fs.mkdirSync(OUTPUT_DIR, { recursive: true });
  const now = new Date();
  const pad = (value, width = 2) => String(value).padStart(width, '0');
  const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}_`
    + `${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}_${pad(now.getMilliseconds(), 3)}`;
  for (let attempt = 0; attempt < 1000; attempt += 1) {
    const candidate = path.join(OUTPUT_DIR, attempt ? `${prefix}${stamp}_${attempt}` : `${prefix}${stamp}`);
    try {
      fs.mkdirSync(candidate);
      return candidate;
    } catch (error) {
      if (error.code !== 'EEXIST') {
        throw error;
      }
    }
  }
  throw new Error(`Could not create a new ${prefix.replace(/_$/, '')} output folder.`);
}

// ocr_server.publish_single_run: move a finished result out of scratch into a new outputs/single_* folder.
function publishSingleRun(stagingDir) {
  const runDir = createRunFolder('single_');
  for (const name of fs.readdirSync(stagingDir).sort()) {
    fs.renameSync(path.join(stagingDir, name), path.join(runDir, name));
  }
  return runDir;
}

// --- Responses ----------------------------------------------------------------------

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

// Like Flask's jsonify: application/json with every non-ASCII character escaped.
function sendJson(res, payload, statusCode = 200) {
  const body = JSON.stringify(payload).replace(/[\u0080-￿]/g,
    (char) => `\\u${char.charCodeAt(0).toString(16).padStart(4, '0')}`);
  send(res, statusCode, body, 'application/json');
}

// The real backend's error body: { success: false, status: 'error', error_code, error, message, ...extra }.
function sendError(res, statusCode, errorCode, message, extra = {}) {
  sendJson(res, { success: false, status: 'error', error_code: errorCode, error: message, message, ...extra }, statusCode);
}

function sendNotFound(res, message = 'Not found') {
  sendError(res, 404, 'not_found', message);
}

function sendUploadTooLarge(res) {
  sendError(res, 413, 'too_large', `The upload is larger than the ${MAX_UPLOAD_MB} MB limit (DEEPSEEK_OCR_MAX_UPLOAD_MB).`);
}

function sendFile(res, filePath) {
  const contentType = CONTENT_TYPES[path.extname(filePath).toLowerCase()] || 'application/octet-stream';
  send(res, 200, fs.readFileSync(filePath), contentType);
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

// Flask's send_from_directory(OUTPUT_DIR, <path>): a file below outputs/, or null (404). The path is
// percent-decoded first, like werkzeug's routing does. Like werkzeug's safe_join it is normalized first, so only
// a path that leaves the folder, an absolute path or (on Windows) a backslash is refused.
function resolveOutputFile(rawPath) {
  let relativePath;
  try {
    relativePath = decodeURIComponent(rawPath);
  } catch (error) {
    return null;
  }
  const normalized = path.posix.normalize(relativePath);
  if (!relativePath || relativePath.includes('\0') || normalized === '..' || normalized.startsWith('../')
    || path.posix.isAbsolute(normalized) || path.win32.isAbsolute(relativePath)
    || (process.platform === 'win32' && relativePath.includes('\\'))) {
    return null;
  }
  const outputRoot = path.resolve(OUTPUT_DIR);
  const filePath = path.resolve(outputRoot, normalized);
  if (!filePath.startsWith(outputRoot + path.sep)) {
    return null;
  }
  return fs.statSync(filePath, { throwIfNoEntry: false })?.isFile() ? filePath : null;
}

// --- Jobs ---------------------------------------------------------------------------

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

function failureMessage(error) {
  return (error && error.message) || (error && error.name) || 'Error';
}

// --- Model loading --------------------------------------------------------------------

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
  updateProgress('loading', 'resolving', 'Checking the model files...', 1);
  await sleep(120);
  if (failCode) {
    throw new ModelLoadError(failCode, mockLoadFailureMessage(failCode));
  }
  const steps = slowDownload ? Number.POSITIVE_INFINITY : 3;
  for (let step = 1; step <= steps; step += 1) {
    if (loadCancelRequested) {
      throw new ModelLoadError('cancelled', 'Model download was cancelled.');
    }
    const bytes = Math.min(MOCK_DOWNLOAD_TOTAL_BYTES - 1, step * 64 * 1024 * 1024);
    const filesDone = Math.min(MOCK_DOWNLOAD_FILES - 1, step);
    const megabytes = (value) => Math.round(value / 1048576).toLocaleString('en-US');
    updateProgress('loading', 'downloading',
      `Downloading model files: ${megabytes(bytes)} of ${megabytes(MOCK_DOWNLOAD_TOTAL_BYTES)} MB`,
      Math.min(55, 5 + Math.floor((50 * bytes) / MOCK_DOWNLOAD_TOTAL_BYTES)), 0, '', '', {
        download_bytes: bytes,
        download_total_bytes: MOCK_DOWNLOAD_TOTAL_BYTES,
        download_files_done: filesDone,
        download_files_total: MOCK_DOWNLOAD_FILES
      });
    await sleep(slowDownload ? 100 : 60);
  }
  if (loadCancelRequested) {
    throw new ModelLoadError('cancelled', 'Model loading was cancelled.');
  }
  updateProgress('loading', 'loading_weights', 'Loading the model into memory...', 60);
  await sleep(120);
  await holdWhileMarkerExists(process.env.MOCK_MODEL_LOAD_HOLD_FILE, () => {
    updateProgress('loading', 'loading_weights', 'Loading the model into memory...', 60);
  }, () => loadCancelRequested);
  if (loadCancelRequested) {
    throw new ModelLoadError('cancelled', 'Model loading was cancelled.');
  }
  modelLoaded = true;
  log('INFO', `Model loaded from ${MODEL_CACHE_DIR}`);
  updateProgress('loaded', 'complete', 'Model ready!', 100);
}

// ocr_server.load_model: starts a load unless one runs or the model is loaded; unsupported_hardware is
// refused at once (ModelLoadError).
function startModelLoad() {
  if (modelLoading) {
    return 'loading';
  }
  if (modelLoaded) {
    if (!activeJob) {
      updateProgress('loaded', 'complete', 'Model already loaded', 100);
    }
    return 'loaded';
  }
  if (process.env.MOCK_LOAD_ERROR_CODE === 'unsupported_hardware') {
    const error = new ModelLoadError('unsupported_hardware', mockLoadFailureMessage('unsupported_hardware'));
    log('ERROR', `Model load refused: ${error.message}`);
    lastLoadError = { error_code: error.errorCode, error: error.message };
    updateProgress('error', 'failed', error.message, 0, 0, '', '', lastLoadError);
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

// ocr_server.wait_for_model: false when shouldStop() turned true first; ModelLoadError when the load fails.
async function waitForModel(shouldStop = null) {
  startModelLoad();
  while (!modelLoaded) {
    if (shouldStop && shouldStop()) {
      return false;
    }
    if (!modelLoading) {
      const failure = lastLoadError || { error_code: 'load_failed', error: 'Model loading failed.' };
      throw new ModelLoadError(failure.error_code, failure.error);
    }
    await sleep(50);
  }
  return true;
}

// --- Queue --------------------------------------------------------------------------

function resetQueueItem(item, status = 'pending') {
  Object.assign(item, {
    status,
    progress: 0,
    progress_detail: null,
    current_image_path: null,
    error: null,
    result: null,
    result_files: [],
    output_dir: null,
    truncated: false,
    page_truncated: item.input_type === 'pdf' ? [] : null,
    page_labels: item.input_type === 'pdf' ? [] : null,
    warnings: []
  });
}

// ocr_server.public_queue_item: includeResults adds the item's result folder and file names.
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
    entry.page_labels = [...(item.page_labels || [])];
  }
  return entry;
}

// ocr_server.get_queue_summary. Diagnostics leave out the result folders: they are named after the documents.
function queueSummary(includeResults = true) {
  const currentItem = queueItems.find((item) => item.status === 'processing');
  const count = (status) => queueItems.filter((item) => item.status === status).length;
  return {
    total: queueItems.length,
    pending: count('pending'),
    processing: count('processing'),
    completed: count('completed'),
    failed: count('failed'),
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

function removeQueueInput(item) {
  removeDirQuietly(item.upload_dir);
}

function queueItemHasInput(item) {
  return Boolean(item.input_path) && Boolean(fs.statSync(item.input_path, { throwIfNoEntry: false })?.isFile());
}

// ocr_server.queue_capacity_error: QueueFullError if one more item of extraBytes would pass a queue limit.
function queueCapacityError(extraBytes) {
  if (queueItems.length >= MAX_QUEUE_ITEMS) {
    return new QueueFullError(`The queue is full (${MAX_QUEUE_ITEMS} items); clear finished items first.`);
  }
  const waiting = queueItems.filter((item) => item.status !== 'completed').reduce((sum, item) => sum + (item.size_bytes || 0), 0);
  if (waiting + extraBytes > MAX_QUEUE_BYTES) {
    return new QueueFullError(`The queue is full (${MAX_QUEUE_MB} MB of files waiting).`);
  }
  return null;
}

function formatQueueProgressDetail(currentPage, totalPages, paused = false) {
  const base = currentPage && totalPages ? `Page ${currentPage}/${totalPages}` : 'Page 1/1';
  return paused ? `${base} (Paused)` : base;
}

// ocr_server.queue_wait_if_paused: waits while the queue is paused; false when a cancel was requested.
async function queueWaitIfPaused(item = null) {
  for (;;) {
    if (item && item.status === 'processing') {
      const detail = item.progress_detail || 'Page 1/1';
      if (queuePaused && !detail.includes('(Paused)')) {
        item.progress_detail = `${detail} (Paused)`;
      }
      if (!queuePaused && detail.includes('(Paused)')) {
        item.progress_detail = detail.replace(' (Paused)', '');
      }
    }
    if (queueCancelRequested) {
      return false;
    }
    if (!queuePaused) {
      return true;
    }
    updateProgress('processing', 'queue', 'Queue paused - waiting to resume...', progressData.progress_percent,
      progressData.chars_generated, progressData.raw_token_stream, progressData.current_page_image);
    await sleep(100);
  }
}

// ocr_server.write_item_metadata.
function writeItemMetadata(itemDir, item, result, status, error = null) {
  const options = item.options;
  const fields = result || {};
  const applied = fields.applied_settings || {};
  const isImage = item.input_type === 'image';
  const has = (name) => Object.prototype.hasOwnProperty.call(fields, name);
  const metadata = {
    filename: item.filename,
    input_type: item.input_type || 'image',
    status,
    error,
    prompt_type: options.prompt_type,
    pdf_page_range: item.pdf_page_range,
    page_count: has('page_count') ? fields.page_count : (isImage ? 1 : null),
    source_page_count: has('source_page_count') ? fields.source_page_count : item.source_page_count,
    page_labels: has('page_labels') ? fields.page_labels : (isImage ? [1] : []),
    base_size: options.base_size,
    image_size: options.image_size,
    crop_mode: options.crop_mode,
    applied_base_size: applied.base_size ?? null,
    applied_image_size: applied.image_size ?? null,
    applied_crop_mode: applied.crop_mode ?? null,
    applied_settings: applied,
    truncated: Boolean(fields.truncated),
    warnings: fields.warnings || [],
    result_files: fields.result_files || [],
    figures: fields.figures || [],
    runtime_backend: 'mock',
    model: `${MODEL_NAME}@${MODEL_REVISION}`,
    processed_at: localIsoString()
  };
  if (item.input_type === 'pdf') {
    metadata.page_truncated = fields.page_truncated || [];
  }
  fs.writeFileSync(path.join(itemDir, 'metadata.json'), JSON.stringify(metadata, null, 2), 'utf-8');
}

// ocr_server.process_queue_item: one item to completion, failure or cancellation; returns its summary entry.
async function processQueueItem(item, queueFolder, doneCount, totalEstimate) {
  const options = item.options;
  const itemDir = path.join(queueFolder, `file_${String(item.id).padStart(3, '0')}_${safeOutputStem(item.filename)}`);
  const label = `[${doneCount + 1}/${totalEstimate}]`;
  const state = { fractionBase: 0, fractionSpan: 1, detail: formatQueueProgressDetail(1, 1), pages: null, image: '' };
  let workDir = null;
  item.attempts = (item.attempts || 0) + 1;
  log('INFO', `Processing ${label} ${item.filename}`);

  const report = (fraction, message, chars = 0, text = '', image = '') => {
    const overall = Math.floor((100 * (doneCount + Math.min(1, fraction))) / Math.max(totalEstimate, 1));
    item.progress = Math.floor(100 * Math.min(1, fraction));
    item.progress_detail = state.pages ? formatQueueProgressDetail(...state.pages, queuePaused) : state.detail;
    updateProgress('processing', 'queue', message, overall, chars, text, image);
  };
  const onText = (text) => {
    const fraction = state.fractionBase + (state.fractionSpan * estimateStreamProgress(text.length)) / 100;
    report(fraction, `${label} ${item.filename} ${state.detail}`, text.length, text, state.image);
  };

  try {
    if (!queueItemHasInput(item)) {
      throw new InputError(INPUT_MISSING, 'input_missing');
    }
    const failure = inferenceFailure(item.filename, `queue-${item.id}`);
    fs.mkdirSync(itemDir, { recursive: true });
    item.output_dir = itemDir;
    workDir = makeRequestDir(`queue-item-${item.id}`);
    let result;
    if (item.input_type === 'pdf') {
      const onPage = (index, number, total, imagePath) => {
        Object.assign(state, {
          fractionBase: index / total,
          fractionSpan: 1 / total,
          image: imagePath,
          pages: [index + 1, total],
          detail: `(page ${number}, ${index + 1}/${total})`
        });
        item.current_image_path = imagePath;
        report(index / total, `${label} ${item.filename} ${state.detail}`, 0, '', imagePath);
      };
      result = await ocrPdfFile(item.input_path, item.filename, options, {
        outputDir: itemDir, workDir, onPage, onText, failure, steps: 5, stepMs: 90,
        shouldStop: async () => !(await queueWaitIfPaused(item))
      });
      if (result.stopped) {
        writeItemMetadata(itemDir, item, result, 'canceled');
        resetQueueItem(item); // Back to pending; its input is kept for the next run.
        return { id: item.id, filename: item.filename, status: 'canceled', output_dir: itemDir, pages_completed: result.page_count };
      }
    } else {
      item.current_image_path = item.input_path;
      Object.assign(state, { detail: '(page 1/1)', pages: [1, 1] });
      report(0, `${label} ${item.filename} (page 1/1)`);
      result = await ocrImageFile(item.input_path, item.filename, options, { outputDir: itemDir, onText, failure, steps: 5, stepMs: 90 });
    }
    writeItemMetadata(itemDir, item, result, 'completed');
    const earlier = item.warnings || [];
    Object.assign(item, {
      status: 'completed',
      progress: 100,
      progress_detail: null,
      current_image_path: null,
      result: result.result,
      result_files: [...result.result_files],
      truncated: result.truncated,
      page_truncated: item.input_type === 'pdf' ? result.page_truncated : null,
      page_labels: item.input_type === 'pdf' ? [...(result.page_labels || [])] : null,
      warnings: [...earlier, ...result.warnings.filter((warning) => !earlier.includes(warning))]
    });
    removeQueueInput(item); // Completed: the uploaded copy is no longer needed.
    log('INFO', `Queue item ${item.id} completed`);
    const entry = {
      id: item.id,
      filename: item.filename,
      status: 'completed',
      output_dir: itemDir,
      result_files: result.result_files,
      truncated: result.truncated,
      warnings: item.warnings
    };
    if (item.input_type === 'pdf') {
      entry.page_truncated = result.page_truncated;
    }
    return entry;
  } catch (error) {
    const message = failureMessage(error);
    log('ERROR', `Queue item ${item.id} failed: ${message}`);
    Object.assign(item, { status: 'failed', error: message, progress_detail: null, current_image_path: null });
    const hasFolder = Boolean(fs.statSync(itemDir, { throwIfNoEntry: false })?.isDirectory());
    if (hasFolder) {
      writeItemMetadata(itemDir, item, null, 'failed', message);
    }
    return { id: item.id, filename: item.filename, status: 'failed', error: message, output_dir: hasFolder ? itemDir : null };
  } finally {
    removeDirQuietly(workDir);
  }
}

function emptyQueueRun(res, canceled = false) {
  sendJson(res, {
    status: 'success',
    success: true,
    queue_folder: null,
    completed: 0,
    failed: 0,
    total: 0,
    canceled,
    truncated: 0,
    results: []
  });
}

// --- Searchable PDF -------------------------------------------------------------------

function platformName() {
  return { darwin: 'Darwin', win32: 'Windows' }[process.platform] || 'Linux';
}

// searchable_pdf.install_hint and language_hint.
function installHint() {
  const system = platformName();
  if (system === 'Darwin') {
    return 'Install Tesseract with Homebrew: brew install tesseract (more languages: brew install tesseract-lang).';
  }
  if (system === 'Windows') {
    return 'Install Tesseract from the UB Mannheim installer (github.com/UB-Mannheim/tesseract/wiki) into its '
      + 'default folder, or set TESSERACT_CMD to the full path of tesseract.exe.';
  }
  return 'Install Tesseract with your package manager, for example: sudo apt install tesseract-ocr '
    + '(more languages: tesseract-ocr-<code>, such as tesseract-ocr-deu).';
}

function languageHint(missing) {
  const system = platformName();
  const names = missing.join(', ');
  if (system === 'Darwin') {
    return `Install the language data for ${names}: brew install tesseract-lang.`;
  }
  if (system === 'Windows') {
    return `Run the Tesseract installer again and select the language data for ${names}.`;
  }
  return `Install the language data for ${names}, for example: sudo apt install tesseract-ocr-${missing[0]}.`;
}

function defaultLanguage() {
  const value = (process.env.DEEPSEEK_OCR_TESSERACT_LANG || '').trim();
  return value && LANGUAGE_SPEC.test(value) ? value : 'eng';
}

function searchableCapabilities() {
  const available = process.env.MOCK_TESSERACT_MISSING !== '1';
  return {
    tesseract_available: available,
    tesseract_version: available ? '5.5.0' : null,
    tesseract_path: available ? '/mock/bin/tesseract' : null,
    languages: available ? TESSERACT_LANGUAGES : [],
    default_language: defaultLanguage(),
    install_hint: available ? null : installHint()
  };
}

// searchable_pdf._normalize_page_labels: Python's int() of each label.
function normalizePageLabels(labels, pageCount) {
  const numbers = [];
  for (const label of labels || []) {
    let number = null;
    if (typeof label === 'number' && Number.isFinite(label)) {
      number = Math.trunc(label);
    } else if (typeof label === 'boolean') {
      number = label ? 1 : 0;
    } else if (typeof label === 'string' && /^[+-]?\d+(?:_\d+)*$/.test(label.trim())) {
      number = parseInt(label.trim().replace(/_/g, ''), 10);
    }
    if (number === null) {
      throw new InputError(`Invalid page number ${pyRepr(label)}.`, 'pdf_invalid');
    }
    if (number < 1 || number > pageCount) {
      throw new InputError(`Page ${number} is outside the PDF (1-${pageCount}).`, 'pdf_invalid');
    }
    numbers.push(number);
  }
  return numbers.length ? numbers : Array.from({ length: pageCount }, (_, index) => index + 1);
}

// searchable_pdf.create_searchable_pdf, simulated: the pages are counted from their /Type /Page objects and every
// page gets a text layer. Returns { language, pages }.
function simulateSearchableExport(pdfBytes, language, pageLabels) {
  const capabilities = searchableCapabilities();
  if (!capabilities.tesseract_available) {
    throw new InputError(`Searchable PDF export needs Tesseract OCR. ${installHint()}`, 'tesseract_missing', 503);
  }
  const spec = String(language || capabilities.default_language).trim();
  if (!LANGUAGE_SPEC.test(spec)) {
    throw new InputError(`Invalid Tesseract language ${pyRepr(spec)}; use codes such as "eng" or "eng+deu".`,
      'language_missing');
  }
  const missing = spec.split('+').filter((code) => !capabilities.languages.includes(code));
  if (missing.length) {
    throw new InputError(`Tesseract has no language data for ${missing.join(', ')}. ${languageHint(missing)}`,
      'language_missing');
  }
  if (!hasPdfHeader(pdfBytes)) {
    throw new InputError('The file is not a PDF.', 'pdf_invalid');
  }
  const text = pdfBytes.toString('latin1');
  if (text.includes('/Encrypt')) {
    throw new InputError('The PDF is password-protected. Remove the password and try again.', 'pdf_invalid');
  }
  const pageCount = (text.match(/\/Type\s*\/Page(?![A-Za-z])/g) || []).length;
  if (!pageCount) {
    throw new InputError('The PDF could not be read: no pages were found. (mock)', 'pdf_invalid');
  }
  const labels = normalizePageLabels(pageLabels, pageCount);
  if (labels.length > SEARCHABLE_PDF_MAX_PAGES) {
    throw new InputError(`The PDF has ${labels.length} pages to process; the limit is ${SEARCHABLE_PDF_MAX_PAGES}.`,
      'too_large', 413);
  }
  if (process.env.MOCK_TESSERACT_FAILURE === '1') {
    throw new InputError('Tesseract failed: simulated crash (mock)', 'tesseract_failed', 500);
  }
  return { language: spec, pages: labels };
}

// --- Diagnostics ----------------------------------------------------------------------

// Bytes of regular files under folder without following links, bounded like ocr_server.measure_tree_bytes.
function measureTreeBytes(folder, deadline, entryBudget) {
  let total = 0;
  let seen = 0;
  const stack = [folder];
  while (stack.length) {
    if (Date.now() > deadline || seen >= entryBudget) {
      return [total, false];
    }
    const folderPath = stack.pop();
    let entries;
    try {
      entries = fs.readdirSync(folderPath, { withFileTypes: true });
    } catch (error) {
      continue;
    }
    for (const entry of entries) {
      seen += 1;
      const full = path.join(folderPath, entry.name);
      if (entry.isDirectory()) {
        stack.push(full);
      } else if (entry.isFile()) {
        try {
          total += fs.lstatSync(full).size;
        } catch (error) {
          // Gone meanwhile.
        }
      }
    }
  }
  return [total, true];
}

function diskUsage() {
  try {
    const stats = fs.statfsSync(fs.existsSync(DATA_ROOT) ? DATA_ROOT : os.homedir());
    return {
      total: stats.blocks * stats.bsize,
      used: (stats.blocks - stats.bfree) * stats.bsize,
      free: stats.bavail * stats.bsize
    };
  } catch (error) {
    return { total: 0, used: 0, free: 0 };
  }
}

function mapGpuTargetToDevice(target) {
  const normalized = String(target || '').trim().toLowerCase();
  if (normalized === 'mlx' || normalized === 'mps') {
    return 'mps';
  }
  return normalized.startsWith('cuda-') ? 'cuda' : 'cpu';
}

function gpuTargetHints() {
  const hint = process.env.DEEPSEEK_OCR_GPU_TARGET || null;
  return { gpu_target_hint: hint, gpu_target_device_hint: hint ? mapGpuTargetToDevice(hint) : null };
}

function collectDiagnostics() {
  const deadline = Date.now() + 3000;
  const [modelBytes, modelsComplete] = measureTreeBytes(MODEL_CACHE_DIR, deadline, 200000);
  const [outputBytes, outputsComplete] = measureTreeBytes(OUTPUT_DIR, deadline, 200000);
  const disk = diskUsage();
  return {
    timestamp: localIsoString(),
    runtime: {
      python_version: `mock backend on Node.js ${process.version}`,
      platform: `${os.type()}-${os.release()}-${os.arch()}`,
      pid: process.pid,
      backend: 'mock',
      torch_compile_enabled: false,
      torch_available: false,
      mlx_available: false,
      torch_import_error: null,
      mlx_import_error: null,
      tls_trust: 'certifi'
    },
    model: {
      model_name: MODEL_NAME,
      model_revision: MODEL_REVISION,
      model_pinned: true,
      loaded: modelLoaded,
      initialized: modelLoaded,
      loading_in_progress: modelLoading,
      last_load_error: lastLoadError,
      preferred_device: 'cpu',
      device: 'cpu',
      dtype: 'float32',
      runtime_backend: 'mock',
      ...gpuTargetHints(),
      cuda_memory: null
    },
    cache: {
      cache_dir: DATA_ROOT,
      model_cache_dir: MODEL_CACHE_DIR,
      output_dir: OUTPUT_DIR,
      model_cache_bytes: modelBytes,
      output_cache_bytes: outputBytes,
      total_cache_bytes: modelBytes + outputBytes,
      sizes_complete: modelsComplete && outputsComplete,
      disk_total_bytes: disk.total,
      disk_used_bytes: disk.used,
      disk_free_bytes: disk.free
    },
    queue: queueSummary(false),
    progress: { ...progressData },
    logs_tail: logTail.slice()
  };
}

// --- Routes ---------------------------------------------------------------------------

async function handleOcr(req, res) {
  const job = tryBeginJob('ocr');
  if (!job) {
    await readBody(req);
    sendBusy(res, 'ocr');
    return;
  }
  let workDir = null;
  let keepProgress = false;
  try {
    const body = await readBody(req);
    if (body.length > MAX_UPLOAD_BYTES) {
      sendUploadTooLarge(res);
      return;
    }
    const form = parseMultipart(body, req.headers['content-type']);
    logRequest('/ocr', form);
    const upload = form.files.find((file) => file.field === 'image');
    if (!upload || !upload.filename) {
      sendError(res, 400, 'no_file', 'No file provided');
      return;
    }
    const filename = upload.filename;
    const options = parseOcrOptions(form.fields);
    workDir = makeRequestDir('ocr');
    const inputPath = saveUpload(upload, path.join(workDir, 'upload'));
    const kind = detectInputKind(inputPath, filename);
    if (kind === 'pdf') {
      selectPdfPages(inputPath, options.pdf_page_range); // Reject bad PDFs before loading the model.
    }
    log('INFO', `OCR request for ${filename} (${kind}, prompt ${options.prompt_type})`);

    if (!modelLoaded) {
      updateProgress('processing', 'ocr', 'Loading the model...', 0);
      try {
        await waitForModel();
      } catch (error) {
        keepProgress = true; // Leave the load error visible in /progress.
        throw error;
      }
    }

    updateProgress('processing', 'ocr', 'Starting OCR...', 1);
    const stagingDir = path.join(workDir, 'result');
    fs.mkdirSync(stagingDir);
    const override = readOcrResponseOverride(options.prompt_type);
    const failure = process.env.MOCK_OCR_ERROR_MESSAGE || inferenceFailure(filename, `ocr-${filename}`);
    let result;
    if (kind === 'pdf') {
      const page = { index: 0, total: 1, number: 1, image: '' };
      const onPage = (index, number, total, imagePath) => {
        Object.assign(page, { index, total, number, image: imagePath });
        updateProgress('processing', 'ocr', `Processing PDF page ${number} (${index + 1}/${total})...`,
          Math.floor((index / total) * 95), 0, '', imagePath);
      };
      const onText = (text) => {
        const fraction = estimateStreamProgress(text.length) / 100;
        updateProgress('processing', 'ocr', `Processing PDF page ${page.number} (${page.index + 1}/${page.total})...`,
          Math.floor(((page.index + fraction) / page.total) * 95), text.length, text, page.image);
      };
      result = await ocrPdfFile(inputPath, filename, options, { outputDir: stagingDir, workDir, onPage, onText, failure, override });
    } else {
      const onText = (text) => {
        updateProgress('processing', 'ocr', 'Generating OCR...', estimateStreamProgress(text.length), text.length, text);
      };
      result = await ocrImageFile(inputPath, filename, options, { outputDir: stagingDir, onText, failure, override });
    }
    delete result.stopped;
    const runDir = publishSingleRun(stagingDir);
    result.output_dir = runDir;
    result.run_folder = path.basename(runDir);
    if (!String(result.result || '').trim()) {
      result.warnings = [...(result.warnings || []), 'The model returned no text for this file.'];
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
  } catch (error) {
    if (error instanceof InputError) {
      log('WARNING', `Invalid OCR request: ${error.message}`);
      sendError(res, error.status, error.errorCode, error.message);
    } else if (error instanceof ModelLoadError) {
      sendModelError(res, error);
    } else {
      log('ERROR', `Error during OCR: ${failureMessage(error)}`);
      sendError(res, 500, 'ocr_failed', failureMessage(error));
    }
  } finally {
    removeDirQuietly(workDir);
    endJob(job);
    if (!keepProgress) {
      updateProgress('idle', '', '', 0, 0, '');
    }
  }
}

async function handleQueueAdd(req, res) {
  const body = await readBody(req);
  if (body.length > MAX_UPLOAD_BYTES) {
    sendUploadTooLarge(res);
    return;
  }
  const form = parseMultipart(body, req.headers['content-type']);
  logRequest('/queue/add', form);
  const uploads = form.files.filter((file) => file.field === 'files' && file.filename);
  if (!uploads.length) {
    sendError(res, 400, 'no_file', 'No files provided');
    return;
  }
  const options = parseOcrOptions(form.fields);
  const uploadsRoot = scratchSubdir('uploads');
  const added = [];
  const skipped = [];
  let queueFull = false;
  for (const upload of uploads) {
    const itemId = nextQueueId;
    nextQueueId += 1;
    let capacityError = queueCapacityError(0); // Refuse early, before storing the copy.
    const uploadDir = path.join(uploadsRoot, `item-${itemId}`);
    let kind;
    let applied;
    try {
      if (capacityError) {
        throw capacityError;
      }
      const inputPath = saveUpload(upload, uploadDir);
      const sizeBytes = fs.statSync(inputPath).size;
      kind = detectInputKind(inputPath, upload.filename);
      let sourcePages = null;
      if (kind === 'pdf') {
        [sourcePages] = selectPdfPages(inputPath, options.pdf_page_range);
      }
      const sizes = appliedSizes(options, kind === 'pdf');
      applied = sizes.applied;
      const item = {
        id: itemId,
        filename: upload.filename,
        input_path: inputPath,
        upload_dir: uploadDir,
        size_bytes: sizeBytes,
        input_type: kind,
        source_page_count: sourcePages,
        options,
        pdf_page_range: kind === 'pdf' ? options.pdf_page_range : null,
        output_dir: null,
        attempts: 0
      };
      resetQueueItem(item);
      item.warnings = [...sizes.notes];
      capacityError = queueCapacityError(sizeBytes);
      if (capacityError) {
        throw capacityError;
      }
      queueItems.push(item);
      log('INFO', `Queued ${upload.filename}`);
    } catch (error) {
      removeDirQuietly(uploadDir);
      queueFull = queueFull || error instanceof QueueFullError;
      let errorCode = 'internal_error';
      if (error instanceof InputError) {
        errorCode = error.errorCode;
      } else if (error && error.code) {
        errorCode = 'invalid_input';
      } else {
        log('ERROR', `Could not add a file to the queue: ${failureMessage(error)}`);
      }
      skipped.push({ filename: upload.filename, reason: failureMessage(error), error_code: errorCode });
      continue;
    }
    added.push({
      id: itemId,
      filename: upload.filename,
      input_type: kind,
      applied_settings: { base_size: applied.base_size, image_size: applied.image_size, crop_mode: applied.crop_mode }
    });
  }
  if (!added.length) {
    const first = skipped[0];
    const status = { too_large: 413, internal_error: 500 }[first.error_code] || 400;
    sendError(res, status, first.error_code, `No file was added: ${first.reason}`, {
      skipped, added: 0, queue_length: queueItems.length, queue_full: queueFull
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
    queue_full: queueFull,
    requested_settings: requestedSettings(options)
  });
}

async function handleQueueProcess(res) {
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
  let keepProgress = false;
  try {
    if (!queueItems.some((item) => item.status === 'pending')) {
      emptyQueueRun(res);
      return;
    }
    if (!modelLoaded) {
      updateProgress('processing', 'queue', 'Loading the model...', 0);
      try {
        if (!(await waitForModel(() => queueCancelRequested))) {
          emptyQueueRun(res, true);
          return;
        }
      } catch (error) {
        keepProgress = true;
        throw error;
      }
      // Items can be removed while the model loads.
      if (!queueItems.some((item) => item.status === 'pending')) {
        emptyQueueRun(res);
        return;
      }
    }
    // Only a run with work gets a folder.
    const queueFolder = createRunFolder('queue_');
    log('INFO', `Processing queue - output folder: ${queueFolder}`);
    const results = [];
    let canceled = false;
    // Items added during the run are picked up; removed ones are skipped.
    for (;;) {
      if (!(await queueWaitIfPaused())) {
        canceled = true;
        break;
      }
      const item = queueItems.find((entry) => entry.status === 'pending');
      if (!item) {
        break;
      }
      const remaining = queueItems.filter((entry) => entry.status === 'pending').length - 1;
      resetQueueItem(item, 'processing');
      item.warnings = appliedSizes(item.options, item.input_type === 'pdf').notes;
      item.progress_detail = formatQueueProgressDetail(1, 1);
      const entry = await processQueueItem(item, queueFolder, results.length, results.length + 1 + remaining);
      if (entry.status === 'canceled') {
        canceled = true;
        break;
      }
      results.push(entry);
    }
    const completed = results.filter((entry) => entry.status === 'completed').length;
    const failed = results.filter((entry) => entry.status === 'failed').length;
    fs.writeFileSync(path.join(queueFolder, 'queue_summary.json'), JSON.stringify({
      processed_at: localIsoString(),
      total_files: results.length,
      completed,
      failed,
      canceled,
      output_folder: queueFolder,
      results
    }, null, 2), 'utf-8');
    log('INFO', `Queue run finished: ${completed} completed, ${failed} failed, canceled=${canceled}`);
    sendJson(res, {
      status: 'success',
      success: true,
      queue_folder: queueFolder,
      completed,
      failed,
      total: results.length,
      canceled,
      truncated: results.filter((entry) => entry.truncated).length,
      results
    });
  } catch (error) {
    if (error instanceof ModelLoadError) {
      sendModelError(res, error);
    } else {
      log('ERROR', `Error processing queue: ${failureMessage(error)}`);
      sendError(res, 500, 'queue_failed', failureMessage(error));
    }
  } finally {
    queueProcessing = false;
    queuePaused = false;
    queueCancelRequested = false;
    endJob(job);
    if (!keepProgress) {
      updateProgress('idle', '', '', 0, 0, '');
    }
  }
}

function handleQueueControl(res, pathname) {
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
}

// Failed items whose uploaded copy still exists go back to pending; the others stay failed and are listed.
function handleRetryFailed(res) {
  if (queueProcessing) {
    sendError(res, 409, 'busy', 'Cannot retry while queue is processing');
    return;
  }
  let retried = 0;
  const missingItems = [];
  for (const item of queueItems) {
    if (item.status !== 'failed') {
      continue;
    }
    if (!queueItemHasInput(item)) {
      item.error = INPUT_MISSING;
      missingItems.push({ id: item.id, filename: item.filename });
      continue;
    }
    resetQueueItem(item);
    retried += 1;
  }
  sendJson(res, { status: 'success', success: true, retried, missing: missingItems.length, missing_items: missingItems });
}

// ocr_server.retry_queue_item: one failed or canceled item back to pending; refused during a run.
function handleRetryItem(res, itemId) {
  const item = queueItems.find((entry) => entry.id === itemId);
  if (!item) {
    sendNotFound(res, 'Item not found');
    return;
  }
  if (item.status === 'processing' || queueProcessing) {
    sendError(res, 409, 'busy', 'Cannot retry an item while the queue is processing.');
    return;
  }
  if (!RETRYABLE_QUEUE_STATUSES.includes(item.status)) {
    sendError(res, 409, 'not_retryable', `Only failed or canceled items can be retried; this one is ${item.status}.`,
      { item_status: item.status });
    return;
  }
  if (!queueItemHasInput(item)) {
    item.error = INPUT_MISSING;
    sendError(res, 409, 'input_missing', INPUT_MISSING);
    return;
  }
  resetQueueItem(item);
  sendJson(res, { status: 'success', success: true, item: publicQueueItem(item) });
}

function handleQueueRemove(res, itemId) {
  const index = queueItems.findIndex((item) => item.id === itemId);
  if (index === -1) {
    sendNotFound(res, 'Item not found');
    return;
  }
  if (queueItems[index].status === 'processing') {
    sendError(res, 409, 'busy', 'Cannot remove item currently processing');
    return;
  }
  removeQueueInput(queueItems[index]);
  queueItems.splice(index, 1);
  sendJson(res, { status: 'success', success: true, message: `Item ${itemId} removed` });
}

function handleQueueClear(res) {
  if (queueProcessing) {
    sendError(res, 409, 'busy', 'Cannot clear queue while processing');
    return;
  }
  queueItems.forEach(removeQueueInput);
  queueItems = [];
  queuePaused = false;
  queueCancelRequested = false;
  sendJson(res, { status: 'success', success: true, message: 'Queue cleared' });
}

// werkzeug's header parameter quoting: a token stays bare, anything else is quoted.
function headerParameter(value) {
  return /^[A-Za-z0-9!#$%&'*+\-.^_`|~]+$/.test(value) ? value : `"${value.replace(/(["\\])/g, '\\$1')}"`;
}

// Flask's send_file(as_attachment=True, download_name=name): a non-ASCII name gets an ASCII fallback plus an
// RFC 5987 filename*.
function attachmentDisposition(name) {
  if (/^[\x00-\x7f]*$/.test(name)) {
    return `attachment; filename=${headerParameter(name)}`;
  }
  const simple = name.normalize('NFKD').replace(/[^\x00-\x7f]/g, '');
  const quoted = [...Buffer.from(name, 'utf8')].map((byte) => {
    const char = String.fromCharCode(byte);
    return /[A-Za-z0-9!#$&+\-.^_`|~]/.test(char) ? char : `%${byte.toString(16).toUpperCase().padStart(2, '0')}`;
  }).join('');
  return `attachment; filename=${headerParameter(simple)}; filename*=UTF-8''${quoted}`;
}

async function handleSearchablePdf(req, res) {
  const body = await readBody(req);
  if (body.length > MAX_UPLOAD_BYTES) {
    sendUploadTooLarge(res);
    return;
  }
  const form = parseMultipart(body, req.headers['content-type']);
  const upload = form.files.find((file) => file.field === 'pdf');
  if (!upload || !upload.filename) {
    sendError(res, 400, 'pdf_invalid', 'No PDF file provided');
    return;
  }
  if (!['.pdf', ''].includes(fileExtension(baseName(upload.filename)))) {
    sendError(res, 400, 'pdf_invalid', 'Searchable export requires a PDF input');
    return;
  }
  const language = optionalText(form.fields.language);
  let pageLabels = null;
  const pageLabelsJson = String(form.fields.page_labels_json || '').trim();
  if (pageLabelsJson) {
    try {
      pageLabels = JSON.parse(pageLabelsJson);
    } catch (error) {
      sendError(res, 400, 'invalid_parameter', 'page_labels_json is not valid JSON');
      return;
    }
    if (!Array.isArray(pageLabels)) {
      sendError(res, 400, 'invalid_parameter', 'page_labels_json must be a list of page numbers');
      return;
    }
  }
  let exported;
  try {
    exported = simulateSearchableExport(upload.data, language, pageLabels);
  } catch (error) {
    if (!(error instanceof InputError)) {
      throw error;
    }
    log('WARNING', `Searchable PDF export failed (${error.errorCode}): ${error.message}`);
    sendError(res, error.status, error.errorCode, error.message);
    return;
  }
  log('INFO', `Searchable PDF export (${exported.language}, ${exported.pages.length} pages)`);
  const stem = splitExtension(baseName(upload.filename))[0] || 'ocr-output';
  send(res, 200, upload.data, 'application/pdf', {
    'Content-Disposition': attachmentDisposition(`${stem}-searchable.pdf`),
    'X-Text-Layer-Pages': String(exported.pages.length),
    'X-Skipped-Text-Pages': '0',
    'X-Tesseract-Language': exported.language
  });
}

async function handleRequest(req, res) {
  if (!discoveryWritten && process.env.MOCK_EARLY_REQUEST_LOG_FILE) {
    fs.appendFileSync(process.env.MOCK_EARLY_REQUEST_LOG_FILE, `${req.method} ${String(req.url || '/').split('?')[0]}\n`);
  }
  if (rejectUnauthorized(req, res)) {
    return;
  }
  // The path as sent, still percent-encoded (like werkzeug, routing decodes it once).
  const rawPath = String(req.url || '/').split('?')[0];
  const pathname = new URL(req.url, `http://${HOST}:${boundPort}`).pathname;
  const route = `${req.method} ${pathname}`;

  try {
    if (route === 'GET /health') {
      sendJson(res, {
        status: 'ok',
        instance: process.env.MOCK_WRONG_INSTANCE === '1' ? crypto.randomUUID() : INSTANCE_ID,
        app_version: APP_VERSION,
        runtime_backend: 'mock',
        torch_compile_enabled: false,
        torch_available: false,
        mlx_available: false,
        model_name: MODEL_NAME,
        model_revision: MODEL_REVISION,
        model_loaded: modelLoaded,
        model_initialized: modelLoaded,
        loading_in_progress: modelLoading,
        active_job: activeJob ? activeJob.kind : null,
        gpu_available: false,
        preferred_gpu_available: false,
        ...gpuTargetHints(),
        preferred_device: 'cpu',
        device_state: 'cpu',
        cuda_memory: null
      });
    } else if (route === 'GET /progress') {
      sendJson(res, progressData);
    } else if (route === 'GET /current_page_image') {
      const imagePath = progressData.current_page_image;
      if (imagePath && fs.statSync(imagePath, { throwIfNoEntry: false })?.isFile()) {
        sendFile(res, imagePath);
      } else {
        sendNotFound(res, 'No page image is being processed.');
      }
    } else if (req.method === 'GET' && rawPath.startsWith('/outputs/')) {
      const filePath = resolveOutputFile(rawPath.slice('/outputs/'.length));
      if (filePath) {
        sendFile(res, filePath);
      } else {
        sendNotFound(res);
      }
    } else if (route === 'GET /model_info') {
      sendJson(res, {
        runtime_backend: 'mock',
        torch_compile_enabled: false,
        torch_available: false,
        mlx_available: false,
        model_name: MODEL_NAME,
        model_revision: MODEL_REVISION,
        model_pinned: true,
        model_download_bytes: MOCK_DOWNLOAD_TOTAL_BYTES,
        cache_dir: MODEL_CACHE_DIR,
        model_loaded: modelLoaded,
        model_initialized: modelLoaded,
        gpu_available: false,
        ...gpuTargetHints(),
        preferred_device: 'cpu',
        device_state: 'cpu',
        gpu_name: null,
        cuda_memory: null
      });
    } else if (route === 'POST /load_model') {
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
    } else if (route === 'POST /load_model/cancel') {
      if (!modelLoading) {
        sendError(res, 409, 'not_loading', 'No model download or load is in progress.');
        return;
      }
      loadCancelRequested = true;
      sendJson(res, { success: true, status: 'cancelling', message: 'Cancelling the model load...' });
    } else if (route === 'POST /ocr') {
      await handleOcr(req, res);
    } else if (route === 'POST /queue/add') {
      await handleQueueAdd(req, res);
    } else if (route === 'GET /queue/status') {
      sendJson(res, queueSummary());
    } else if (route === 'POST /queue/process') {
      await handleQueueProcess(res);
    } else if (route === 'POST /queue/clear') {
      handleQueueClear(res);
    } else if (['POST /queue/pause', 'POST /queue/resume', 'POST /queue/cancel'].includes(route)) {
      handleQueueControl(res, pathname);
    } else if (route === 'POST /queue/retry_failed') {
      handleRetryFailed(res);
    } else if (req.method === 'POST' && /^\/queue\/retry\/\d+$/.test(pathname)) {
      handleRetryItem(res, Number(pathname.slice('/queue/retry/'.length)));
    } else if (req.method === 'DELETE' && /^\/queue\/remove\/\d+$/.test(pathname)) {
      handleQueueRemove(res, Number(pathname.slice('/queue/remove/'.length)));
    } else if (route === 'GET /searchable_pdf/capabilities') {
      sendJson(res, searchableCapabilities());
    } else if (route === 'POST /searchable_pdf') {
      await handleSearchablePdf(req, res);
    } else if (route === 'GET /diagnostics') {
      sendJson(res, collectDiagnostics());
    } else {
      // Unknown routes, and known routes with another method, like the backend's NotFound handler.
      await readBody(req);
      sendNotFound(res);
    }
  } catch (error) {
    if (error instanceof InputError) {
      sendError(res, error.status, error.errorCode, error.message);
      return;
    }
    throw error;
  }
}

const server = http.createServer((req, res) => {
  handleRequest(req, res).catch((error) => {
    log('ERROR', `Request failed: ${failureMessage(error)}`);
    if (!res.headersSent) {
      sendError(res, 500, 'internal_error', failureMessage(error));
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
    data_dir: DATA_ROOT,
    started_at: localIsoString()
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
  removeSession();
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
    setTimeout(() => {
      writeDiscoveryFile();
      discoveryWritten = true;
      log('INFO', `Mock backend listening on http://${HOST}:${boundPort}`);
    }, Math.max(0, Number(process.env.MOCK_DISCOVERY_DELAY_MS) || 0));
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
