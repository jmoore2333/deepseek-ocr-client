'use strict';

// Main-process side of the local backend connection contract.
//
// Every backend launch gets a free loopback port, a random API token and an
// instance id. The token travels only in the child's environment (never in
// argv) and in the X-DeepSeek-Token header of requests sent through one
// axios client that ignores HTTP(S)_PROXY. Readiness means /health answers
// with status 'ok' and this launch's instance id, so a stale or foreign
// server on the same port is never adopted.

const crypto = require('crypto');
const net = require('net');
const axios = require('axios');

const BACKEND_HOST = '127.0.0.1';
const API_TOKEN_HEADER = 'X-DeepSeek-Token';
// Exit code of a backend that could not bind its port; main retries once.
const BIND_ERROR_EXIT_CODE = 98;
const BIND_ERROR_MARKER = 'DEEPSEEK_OCR_BIND_ERROR:';
const LOOPBACK_NO_PROXY_HOSTS = ['127.0.0.1', 'localhost'];
const MAX_LOG_LINE_CHARS = 8000;

/** Resolve with a loopback port that was free a moment ago (the OS picks it). */
function pickFreePort(host = BACKEND_HOST) {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.unref();
    server.once('error', reject);
    server.listen({ port: 0, host, exclusive: true }, () => {
      const { port } = server.address();
      server.close((error) => (error ? reject(error) : resolve(port)));
    });
  });
}

function createBackendIdentity() {
  return {
    token: crypto.randomBytes(32).toString('hex'),
    instance: crypto.randomUUID()
  };
}

function readEnvCaseInsensitive(env, name) {
  const upper = name.toUpperCase();
  return Object.keys(env)
    .filter((key) => key.toUpperCase() === upper)
    .map((key) => env[key])
    .filter((value) => typeof value === 'string' && value.trim());
}

/** Union of NO_PROXY lists (in any casing) plus the loopback hosts, without duplicates. */
function mergeNoProxy(...lists) {
  const entries = [];
  const seen = new Set();
  for (const value of [...lists, LOOPBACK_NO_PROXY_HOSTS.join(',')]) {
    for (const entry of String(value || '').split(/[\s,]+/)) {
      const key = entry.toLowerCase();
      if (entry && !seen.has(key)) {
        seen.add(key);
        entries.push(entry);
      }
    }
  }
  return entries.join(',');
}

/**
 * Environment for one backend launch (real Python backend and mock alike).
 * `launchEnv` carries the launch-specific extras (GPU target, mock flags).
 */
const INHERITED_MODEL_CACHE_VARS = new Set([
  'TRANSFORMERS_CACHE',
  'PYTORCH_TRANSFORMERS_CACHE',
  'PYTORCH_PRETRAINED_BERT_CACHE',
  'HUGGINGFACE_HUB_CACHE'
]);

function buildBackendEnv({
  baseEnv,
  launchEnv = {},
  port,
  token,
  instance,
  dataRoot,
  modelCacheDir,
  discoveryFile,
  appVersion,
  mock = false
}) {
  const noProxy = mergeNoProxy(...readEnvCaseInsensitive(baseEnv, 'NO_PROXY'));
  const env = { ...baseEnv, ...launchEnv };
  // Windows keeps one spelling per variable; drop every inherited spelling first.
  // Legacy model-cache variables are dropped too: transformers 4.x still reads them
  // as its default cache_dir, so an inherited value would send model downloads
  // outside the data root (HF_HOME/HF_HUB_CACHE below are authoritative).
  for (const key of Object.keys(env)) {
    const upper = key.toUpperCase();
    if (upper === 'NO_PROXY' || INHERITED_MODEL_CACHE_VARS.has(upper)) {
      delete env[key];
    }
  }
  Object.assign(env, {
    DEEPSEEK_OCR_HOST: BACKEND_HOST,
    DEEPSEEK_OCR_PORT: String(port),
    DEEPSEEK_OCR_API_TOKEN: token,
    DEEPSEEK_OCR_INSTANCE_ID: instance,
    DEEPSEEK_OCR_DATA_DIR: dataRoot,
    // Legacy name, still read by older backends.
    DEEPSEEK_OCR_CACHE_DIR: dataRoot,
    DEEPSEEK_OCR_MODEL_CACHE_DIR: modelCacheDir,
    HF_HOME: modelCacheDir,
    HF_HUB_CACHE: modelCacheDir,
    HF_HUB_DISABLE_TELEMETRY: '1',
    DEEPSEEK_OCR_DISCOVERY_FILE: discoveryFile,
    DEEPSEEK_OCR_APP_VERSION: appVersion,
    NO_PROXY: noProxy,
    no_proxy: noProxy,
    // Windows would otherwise encode piped stdio in the ANSI code page.
    PYTHONUTF8: '1',
    PYTHONIOENCODING: 'utf-8'
  });
  if (mock) {
    env.MOCK_BACKEND_PORT = String(port);
  }
  return env;
}

/**
 * The one HTTP client for main -> backend traffic: loopback only, no proxy
 * from the environment, no redirects (they would carry the token elsewhere).
 */
function createBackendClient({ port, token, host = BACKEND_HOST }) {
  return axios.create({
    baseURL: `http://${host}:${port}`,
    proxy: false,
    maxRedirects: 0,
    headers: { [API_TOKEN_HEADER]: token }
  });
}

/** 'ready' for this launch's backend, 'foreign' for another server, else 'starting'. */
function evaluateHealth(data, expectedInstance) {
  if (!data || typeof data !== 'object' || data.status !== 'ok') {
    return 'starting';
  }
  return data.instance === expectedInstance ? 'ready' : 'foreign';
}

function describeExitStatus({ code = null, signal = null } = {}) {
  if (code !== null && code !== undefined) {
    return `exit code ${code}`;
  }
  return signal ? `signal ${signal}` : 'unknown exit status';
}

function lastMatchingLine(text, pattern) {
  const lines = String(text || '').split(/\r?\n/).filter((line) => pattern.test(line));
  return lines.length ? lines[lines.length - 1].trim() : '';
}

/**
 * Explain why a backend process ended before it became ready.
 * Returns { kind: 'spawn'|'bind'|'import'|'other', message }.
 */
function describeStartupExit({ code = null, signal = null, spawnError = null, stderrTail = '' } = {}) {
  if (spawnError) {
    return { kind: 'spawn', message: `The OCR backend could not be started: ${spawnError}` };
  }
  const bindLine = lastMatchingLine(stderrTail, new RegExp(BIND_ERROR_MARKER));
  if (code === BIND_ERROR_EXIT_CODE || bindLine) {
    const detail = bindLine ? bindLine.slice(bindLine.indexOf(BIND_ERROR_MARKER) + BIND_ERROR_MARKER.length).trim() : '';
    return {
      kind: 'bind',
      message: `The OCR backend could not listen on a local port${detail ? ` (${detail})` : ''}.`
    };
  }
  const importLine = lastMatchingLine(stderrTail, /\b(ModuleNotFoundError|ImportError)\b|DLL load failed/);
  if (importLine) {
    return {
      kind: 'import',
      message: `The OCR backend could not load its Python packages: ${importLine}`
    };
  }
  return {
    kind: 'other',
    message: `The OCR backend exited during startup (${describeExitStatus({ code, signal })}).`
  };
}

/** The last `maxLines` non-empty lines of `text`. */
function tailLines(text, maxLines = 12) {
  const lines = String(text || '').split(/\r?\n/).filter((line) => line.trim());
  return lines.slice(-maxLines).join('\n');
}

/** Rolling buffer that keeps the last `maxChars` characters of a stream. */
function createTextTail(maxChars = 6000) {
  let text = '';
  return {
    append(chunk) {
      text = (text + chunk).slice(-maxChars);
    },
    toString() {
      return text;
    }
  };
}

function finishLine(line) {
  // A carriage return redraws the line (progress bars); keep what a terminal shows.
  const withoutTrailingCr = line.endsWith('\r') ? line.slice(0, -1) : line;
  return withoutTrailingCr.slice(withoutTrailingCr.lastIndexOf('\r') + 1);
}

/**
 * Split a decoded text stream into whole lines, so a log entry never holds
 * half a line (or half a file name). Call flush() when the stream ends.
 */
function createLineSplitter(onLine, maxLineChars = MAX_LOG_LINE_CHARS) {
  let pending = '';
  const emit = (line) => {
    const finished = finishLine(line);
    if (finished.trim()) {
      onLine(finished);
    }
  };
  return {
    push(chunk) {
      pending += chunk;
      let newline = pending.indexOf('\n');
      while (newline !== -1) {
        emit(pending.slice(0, newline));
        pending = pending.slice(newline + 1);
        newline = pending.indexOf('\n');
      }
      const lastCr = pending.lastIndexOf('\r');
      if (lastCr !== -1 && lastCr < pending.length - 1) {
        pending = pending.slice(lastCr + 1);
      }
      if (pending.length > maxLineChars) {
        emit(pending);
        pending = '';
      }
    },
    flush() {
      emit(pending);
      pending = '';
    }
  };
}

module.exports = {
  API_TOKEN_HEADER,
  BACKEND_HOST,
  BIND_ERROR_EXIT_CODE,
  buildBackendEnv,
  createBackendClient,
  createBackendIdentity,
  createLineSplitter,
  createTextTail,
  describeExitStatus,
  describeStartupExit,
  evaluateHealth,
  mergeNoProxy,
  pickFreePort,
  tailLines
};
