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
// Like the real backend it logs to stderr (file names included) and prints the
// model's token stream to stdout.
//
// Test switches (environment):
//   MOCK_WRONG_INSTANCE=1               /health reports another instance id
//   MOCK_DOCUMENT_MARKDOWN_FILE=<file>   document-mode OCR returns this markdown
//   MOCK_BIND_ERROR_ONCE_FILE=<file>     if <file> does not exist yet: create it,
//                                        then fail like a taken port (exit 98)
//   MOCK_IMPORT_ERROR_ONCE_FILE=<file>   likewise, but fail like a missing Python
//                                        package (traceback, exit 1)
//   MOCK_STARTUP_DELAY_MS=<ms>           wait this long before binding (slow start)
//   MOCK_MODEL_LOAD_HOLD_FILE=<file>     model loading stays at 'loading' while
//                                        <file> exists (a stuck first download)
//   MOCK_OCR_RESPONSE_FILE=<file>        JSON object keyed by prompt type; the
//                                        entry is merged into the /ocr response
//                                        (its raw_tokens are also streamed)
//   MOCK_OCR_ERROR_MESSAGE=<text>        /ocr fails with HTTP 500 and this message
//   MOCK_REQUEST_LOG_FILE=<file>         append one JSON line per /ocr and
//                                        /queue/add request with its form fields
//
// Like the real backend, /queue/process with nothing pending answers
// queue_folder: null and creates no folder.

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

function updateProgress(status, stage = '', message = '', progressPercent = 0, charsGenerated = 0, rawTokenStream = '', currentPageImage = '') {
  progressData = {
    status,
    stage,
    message,
    progress_percent: Math.max(0, Math.min(100, Math.round(progressPercent))),
    chars_generated: charsGenerated,
    raw_token_stream: rawTokenStream,
    current_page_image: currentPageImage,
    timestamp: nowSeconds()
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

async function holdWhileMarkerExists(markerFile, onHold) {
  while (markerFile && fs.existsSync(markerFile)) {
    onHold();
    await sleep(100);
  }
}

function queueSummary() {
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
    items: queueItems.map((item) => ({
      id: item.id,
      filename: item.filename,
      status: item.status,
      progress: item.progress,
      progress_detail: item.progress_detail,
      error: item.error
    })),
    current_file: currentItem
      ? {
          id: currentItem.id,
          filename: currentItem.filename,
          image_path: currentItem.current_image_path,
          progress: currentItem.progress,
          progress_detail: currentItem.progress_detail
        }
      : null
  };
}

function send(res, statusCode, body, contentType) {
  const headers = {
    'Cache-Control': 'no-store',
    'X-Content-Type-Options': 'nosniff'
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

async function kickModelLoading() {
  if (modelLoaded || modelLoading) {
    return;
  }
  modelLoading = true;
  const stages = [
    { stage: 'tokenizer', message: 'Loading tokenizer...', percent: 20 },
    { stage: 'model', message: 'Downloading model files...', percent: 45 },
    { stage: 'gpu', message: 'Optimizing model on GPU...', percent: 70 },
    { stage: 'warmup', message: 'Running warmup inference...', percent: 92 }
  ];

  for (const item of stages) {
    updateProgress('loading', item.stage, item.message, item.percent);
    await sleep(120);
    if (item.stage === 'model') {
      await holdWhileMarkerExists(process.env.MOCK_MODEL_LOAD_HOLD_FILE, () => {
        updateProgress('loading', item.stage, item.message, item.percent);
      });
    }
  }

  modelLoaded = true;
  modelLoading = false;
  log('INFO', `Model loaded from ${MODEL_CACHE_DIR || 'the default cache'}`);
  updateProgress('loaded', 'complete', 'Model ready!', 100);
}

async function ensureModelLoaded() {
  if (modelLoaded) {
    return;
  }
  await kickModelLoading();
}

async function processMockQueue() {
  if (queueProcessing) {
    return null;
  }

  queueProcessing = true;
  queuePaused = false;
  queueCancelRequested = false;
  const pendingItems = queueItems.filter((item) => item.status === 'pending');
  const results = [];
  const totalItems = Math.max(pendingItems.length, 1);
  const rawTokens = buildMockRawTokens();
  const queueFolder = pendingItems.length > 0 ? path.join(OUTPUT_DIR || DATA_DIR, `queue_${Date.now()}`) : null;

  for (let itemIdx = 0; itemIdx < pendingItems.length; itemIdx += 1) {
    if (queueCancelRequested) {
      break;
    }
    const item = pendingItems[itemIdx];
    const pageCount = item.filename.toLowerCase().endsWith('.pdf') ? 3 : 1;

    item.status = 'processing';
    item.error = null;
    log('INFO', `Processing [${itemIdx + 1}/${pendingItems.length}] ${item.filename}`);

    for (let pageNum = 1; pageNum <= pageCount; pageNum += 1) {
      while (queuePaused && !queueCancelRequested) {
        item.progress_detail = `Page ${pageNum}/${pageCount} (Paused)`;
        await sleep(80);
      }
      if (queueCancelRequested) {
        item.status = 'pending';
        item.progress = 0;
        item.progress_detail = null;
        item.current_image_path = null;
        break;
      }
      item.progress_detail = `Page ${pageNum}/${pageCount}`;
      item.current_image_path = null;

      for (let step = 1; step <= 5; step += 1) {
        const pageStepProgress = Math.round((((pageNum - 1) + step / 5) / pageCount) * 100);
        item.progress = Math.min(pageStepProgress, 95);

        const overallProgress = Math.round(((itemIdx + item.progress / 100) / totalItems) * 100);
        const charsGenerated = Math.round(rawTokens.length * (step / 5));

        updateProgress(
          'processing',
          'queue',
          `[${itemIdx + 1}/${pendingItems.length}] ${item.filename} (${item.progress_detail.toLowerCase()})`,
          overallProgress,
          charsGenerated,
          rawTokens.slice(0, charsGenerated)
        );

        await sleep(90);
      }
      printTokenStream(rawTokens);
    }
    if (queueCancelRequested) {
      break;
    }

    item.status = 'completed';
    item.progress = 100;
    item.progress_detail = null;
    item.result = `Mock queue OCR output for ${item.filename}`;
    item.current_image_path = null;

    results.push({
      id: item.id,
      filename: item.filename,
      status: 'completed',
      output_dir: path.join(queueFolder, `file_${String(item.id).padStart(3, '0')}`)
    });
  }

  updateProgress('idle', '', '', 0, 0, '');
  queuePaused = false;
  queueCancelRequested = false;
  queueProcessing = false;
  return { results, queueFolder };
}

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
      sendJson(res, { status: 'error', message: 'Not found' }, 404);
      return;
    }
    const contentType = CONTENT_TYPES[path.extname(filePath).toLowerCase()] || 'application/octet-stream';
    send(res, 200, fs.readFileSync(filePath), contentType);
    return;
  }

  if (req.method === 'GET' && pathname === '/model_info') {
    sendJson(res, {
      model_name: 'mock/deepseek-ocr',
      cache_dir: MODEL_CACHE_DIR,
      model_loaded: modelLoaded,
      gpu_available: false,
      device_state: 'cpu',
      gpu_name: null
    });
    return;
  }

  if (req.method === 'POST' && pathname === '/load_model') {
    kickModelLoading().catch((error) => {
      modelLoading = false;
      updateProgress('error', 'failed', error.message, 0);
    });
    sendJson(res, { status: 'success', message: 'Model loading started' });
    return;
  }

  if (req.method === 'POST' && pathname === '/ocr') {
    await ensureModelLoaded();
    const body = await readBody(req);
    const bodyText = body.toString('latin1');
    logRequest('/ocr', bodyText);
    const promptType = parseMultipartField(bodyText, 'prompt_type', 'document');
    const filename = parseMultipartFilenames(bodyText)[0] || 'input.jpg';
    if (process.env.MOCK_OCR_ERROR_MESSAGE) {
      log('ERROR', `OCR failed for ${filename}`);
      sendJson(res, { status: 'error', message: process.env.MOCK_OCR_ERROR_MESSAGE }, 500);
      return;
    }
    const isPdf = filename.toLowerCase().endsWith('.pdf');
    const pageCount = isPdf ? 3 : 1;
    const override = readOcrResponseOverride(promptType);
    const rawTokens = override && typeof override.raw_tokens === 'string' ? override.raw_tokens : buildMockRawTokens();
    const pageImagePath = isPdf && OUTPUT_DIR ? path.join(OUTPUT_DIR, 'pdf_pages', 'page_1.png') : '';
    log('INFO', `OCR request for ${filename} (prompt ${promptType})`);

    for (let step = 1; step <= 4; step += 1) {
      const chars = Math.round(rawTokens.length * (step / 4));
      updateProgress('processing', 'ocr', `Processing ${filename}...`, 15 + step * 20, chars, rawTokens.slice(0, chars), pageImagePath);
      await sleep(70);
    }
    printTokenStream(rawTokens);

    let resultText;
    if (promptType === 'document') {
      resultText = readDocumentMarkdownOverride() ?? (isPdf
        ? '## Page 1\n\nMock PDF OCR output.\n\n## Page 2\n\nMock PDF OCR output.'
        : '# Mock OCR Output\n\nThis is a mock markdown OCR result.');
    } else {
      resultText = isPdf
        ? 'Mock plain-text OCR output for PDF input.'
        : 'Mock plain-text OCR output for image input.';
    }

    updateProgress('idle', '', '', 0, 0, '');
    log('INFO', `OCR finished for ${filename}`);
    sendJson(res, {
      status: 'success',
      result: resultText,
      boxes_image_path: null,
      prompt_type: promptType,
      raw_tokens: rawTokens,
      is_pdf: isPdf,
      page_count: pageCount,
      page_labels: isPdf ? ['1', '2', '3'] : [],
      page_texts: isPdf
        ? ['Mock PDF OCR output page 1.', 'Mock PDF OCR output page 2.', 'Mock PDF OCR output page 3.']
        : [],
      ...(override || {})
    });
    return;
  }

  if (req.method === 'POST' && pathname === '/queue/add') {
    const body = await readBody(req);
    const bodyText = body.toString('latin1');
    logRequest('/queue/add', bodyText);
    const filenames = parseMultipartFilenames(bodyText);
    const promptType = parseMultipartField(bodyText, 'prompt_type', 'document');
    const baseSize = Number(parseMultipartField(bodyText, 'base_size', '1024'));
    const imageSize = Number(parseMultipartField(bodyText, 'image_size', '640'));
    const cropMode = parseMultipartField(bodyText, 'crop_mode', 'true').toLowerCase() === 'true';
    const pdfPageRange = parseMultipartField(bodyText, 'pdf_page_range', '').trim() || null;

    if (!filenames.length) {
      sendJson(res, { status: 'error', message: 'No files provided' }, 400);
      return;
    }

    const added = [];
    for (const filename of filenames) {
      const item = {
        id: nextQueueId,
        filename,
        status: 'pending',
        progress: 0,
        progress_detail: null,
        error: null,
        current_image_path: null,
        prompt_type: promptType,
        base_size: baseSize,
        image_size: imageSize,
        crop_mode: cropMode,
        pdf_page_range: pdfPageRange
      };
      nextQueueId += 1;
      queueItems.push(item);
      added.push({ id: item.id, filename: item.filename });
      log('INFO', `Queued ${filename}`);
    }

    sendJson(res, {
      status: 'success',
      added: added.length,
      files: added,
      queue_length: queueItems.length
    });
    return;
  }

  if (req.method === 'GET' && pathname === '/queue/status') {
    sendJson(res, queueSummary());
    return;
  }

  if (req.method === 'POST' && pathname === '/queue/process') {
    await ensureModelLoaded();
    const run = await processMockQueue();
    if (run === null) {
      sendJson(res, { status: 'error', message: 'Queue already processing' }, 409);
      return;
    }
    const { results, queueFolder } = run;
    const completed = results.filter((item) => item.status === 'completed').length;
    const failed = results.filter((item) => item.status === 'failed').length;
    sendJson(res, {
      status: 'success',
      queue_folder: queueFolder,
      completed,
      failed,
      total: results.length,
      canceled: false,
      results
    });
    return;
  }

  if (req.method === 'POST' && pathname === '/queue/clear') {
    if (queueProcessing) {
      sendJson(res, { status: 'error', message: 'Cannot clear queue while processing' }, 409);
      return;
    }
    queueItems = [];
    updateProgress('idle', '', '', 0, 0, '');
    sendJson(res, { status: 'success', message: 'Queue cleared' });
    return;
  }

  if (req.method === 'POST' && pathname === '/queue/pause') {
    if (!queueProcessing) {
      sendJson(res, { status: 'error', message: 'Queue is not processing' }, 409);
      return;
    }
    queuePaused = true;
    sendJson(res, { status: 'success', message: 'Queue paused' });
    return;
  }

  if (req.method === 'POST' && pathname === '/queue/resume') {
    if (!queueProcessing) {
      sendJson(res, { status: 'error', message: 'Queue is not processing' }, 409);
      return;
    }
    queuePaused = false;
    sendJson(res, { status: 'success', message: 'Queue resumed' });
    return;
  }

  if (req.method === 'POST' && pathname === '/queue/cancel') {
    if (!queueProcessing) {
      sendJson(res, { status: 'error', message: 'Queue is not processing' }, 409);
      return;
    }
    queueCancelRequested = true;
    queuePaused = false;
    sendJson(res, { status: 'success', message: 'Queue cancellation requested' });
    return;
  }

  if (req.method === 'POST' && pathname === '/queue/retry_failed') {
    if (queueProcessing) {
      sendJson(res, { status: 'error', message: 'Cannot retry while queue is processing' }, 409);
      return;
    }
    let retried = 0;
    queueItems = queueItems.map((item) => {
      if (item.status === 'failed') {
        retried += 1;
        return {
          ...item,
          status: 'pending',
          progress: 0,
          progress_detail: null,
          error: null
        };
      }
      return item;
    });
    sendJson(res, { status: 'success', retried });
    return;
  }

  if (req.method === 'DELETE' && pathname.startsWith('/queue/remove/')) {
    const idText = pathname.slice('/queue/remove/'.length);
    const itemId = Number(idText);
    const idx = queueItems.findIndex((item) => item.id === itemId);
    if (idx === -1) {
      sendJson(res, { status: 'error', message: 'Item not found' }, 404);
      return;
    }
    queueItems.splice(idx, 1);
    sendJson(res, { status: 'success', message: `Item ${itemId} removed` });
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
        model_name: 'mock/deepseek-ocr',
        loaded: modelLoaded,
        device: 'cpu'
      },
      queue: queueSummary(),
      progress: progressData,
      logs_tail: logTail.slice()
    });
    return;
  }

  sendJson(res, { status: 'error', message: 'Not found' }, 404);
}

const server = http.createServer((req, res) => {
  handleRequest(req, res).catch((error) => {
    log('ERROR', `Request failed: ${error.message}`);
    if (!res.headersSent) {
      sendJson(res, { status: 'error', message: error.message }, 500);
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
