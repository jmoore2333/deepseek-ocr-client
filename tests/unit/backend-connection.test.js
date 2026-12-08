'use strict';

const assert = require('node:assert/strict');
const http = require('node:http');
const net = require('node:net');
const { after, before, describe, it } = require('node:test');

const {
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
} = require('../../lib/backend-connection');

const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;

function listen(server) {
  return new Promise((resolve) => {
    server.listen(0, BACKEND_HOST, () => resolve(server.address().port));
  });
}

function close(server) {
  return new Promise((resolve) => server.close(() => resolve()));
}

function launchOptions(overrides = {}) {
  return {
    baseEnv: { PATH: '/usr/bin', HOME: '/home/someone' },
    port: 54321,
    token: 'a'.repeat(64),
    instance: '00000000-0000-4000-8000-000000000000',
    dataRoot: '/data/root',
    modelCacheDir: '/data/root/models',
    discoveryFile: '/profile/backend.json',
    appVersion: '2.1.0',
    ...overrides
  };
}

describe('pickFreePort', () => {
  it('returns a loopback port that can be bound right away', async () => {
    const port = await pickFreePort();
    assert.ok(Number.isInteger(port) && port > 0 && port < 65536);
    const server = net.createServer();
    await new Promise((resolve, reject) => {
      server.once('error', reject);
      server.listen(port, BACKEND_HOST, resolve);
    });
    assert.equal(server.address().port, port);
    await close(server);
  });

  it('picks a different port while the previous one is in use', async () => {
    const first = await pickFreePort();
    const server = net.createServer();
    await new Promise((resolve) => server.listen(first, BACKEND_HOST, resolve));
    try {
      assert.notEqual(await pickFreePort(), first);
    } finally {
      await close(server);
    }
  });
});

describe('createBackendIdentity', () => {
  it('creates a 256-bit hex token and a UUID instance, new on every call', () => {
    const first = createBackendIdentity();
    const second = createBackendIdentity();
    assert.match(first.token, /^[0-9a-f]{64}$/);
    assert.match(first.instance, UUID_PATTERN);
    assert.notEqual(first.token, second.token);
    assert.notEqual(first.instance, second.instance);
  });
});

describe('mergeNoProxy', () => {
  it('appends the loopback hosts', () => {
    assert.equal(mergeNoProxy(), '127.0.0.1,localhost');
  });

  it('keeps existing entries and drops duplicates in any casing', () => {
    assert.equal(
      mergeNoProxy('corp.example, LOCALHOST', 'corp.example,.internal', ''),
      'corp.example,LOCALHOST,.internal,127.0.0.1'
    );
  });
});

describe('buildBackendEnv', () => {
  it('sets every variable of the connection contract', () => {
    const env = buildBackendEnv(launchOptions());
    assert.deepEqual(
      {
        DEEPSEEK_OCR_HOST: env.DEEPSEEK_OCR_HOST,
        DEEPSEEK_OCR_PORT: env.DEEPSEEK_OCR_PORT,
        DEEPSEEK_OCR_API_TOKEN: env.DEEPSEEK_OCR_API_TOKEN,
        DEEPSEEK_OCR_INSTANCE_ID: env.DEEPSEEK_OCR_INSTANCE_ID,
        DEEPSEEK_OCR_DATA_DIR: env.DEEPSEEK_OCR_DATA_DIR,
        DEEPSEEK_OCR_CACHE_DIR: env.DEEPSEEK_OCR_CACHE_DIR,
        DEEPSEEK_OCR_MODEL_CACHE_DIR: env.DEEPSEEK_OCR_MODEL_CACHE_DIR,
        HF_HOME: env.HF_HOME,
        HF_HUB_CACHE: env.HF_HUB_CACHE,
        HF_HUB_DISABLE_TELEMETRY: env.HF_HUB_DISABLE_TELEMETRY,
        DEEPSEEK_OCR_DISCOVERY_FILE: env.DEEPSEEK_OCR_DISCOVERY_FILE,
        DEEPSEEK_OCR_APP_VERSION: env.DEEPSEEK_OCR_APP_VERSION,
        NO_PROXY: env.NO_PROXY,
        no_proxy: env.no_proxy,
        PYTHONUTF8: env.PYTHONUTF8,
        PYTHONIOENCODING: env.PYTHONIOENCODING
      },
      {
        DEEPSEEK_OCR_HOST: '127.0.0.1',
        DEEPSEEK_OCR_PORT: '54321',
        DEEPSEEK_OCR_API_TOKEN: 'a'.repeat(64),
        DEEPSEEK_OCR_INSTANCE_ID: '00000000-0000-4000-8000-000000000000',
        DEEPSEEK_OCR_DATA_DIR: '/data/root',
        DEEPSEEK_OCR_CACHE_DIR: '/data/root',
        DEEPSEEK_OCR_MODEL_CACHE_DIR: '/data/root/models',
        HF_HOME: '/data/root/models',
        HF_HUB_CACHE: '/data/root/models',
        HF_HUB_DISABLE_TELEMETRY: '1',
        DEEPSEEK_OCR_DISCOVERY_FILE: '/profile/backend.json',
        DEEPSEEK_OCR_APP_VERSION: '2.1.0',
        NO_PROXY: '127.0.0.1,localhost',
        no_proxy: '127.0.0.1,localhost',
        PYTHONUTF8: '1',
        PYTHONIOENCODING: 'utf-8'
      }
    );
    assert.equal(env.PATH, '/usr/bin');
    assert.equal(env.MOCK_BACKEND_PORT, undefined);
  });

  it('overrides inherited values that point elsewhere', () => {
    const env = buildBackendEnv(launchOptions({
      baseEnv: {
        DEEPSEEK_OCR_PORT: '5000',
        DEEPSEEK_OCR_API_TOKEN: 'stale',
        HF_HOME: '/real/hf',
        DEEPSEEK_OCR_DISCOVERY_FILE: '/real/profile/backend.json'
      }
    }));
    assert.equal(env.DEEPSEEK_OCR_PORT, '54321');
    assert.equal(env.DEEPSEEK_OCR_API_TOKEN, 'a'.repeat(64));
    assert.equal(env.HF_HOME, '/data/root/models');
    assert.equal(env.DEEPSEEK_OCR_DISCOVERY_FILE, '/profile/backend.json');
  });

  it('merges every inherited NO_PROXY spelling into exactly two keys', () => {
    const baseEnv = { NO_PROXY: 'corp.example', no_proxy: 'localhost,.lan', No_Proxy: 'other.example' };
    const env = buildBackendEnv(launchOptions({ baseEnv }));
    const keys = Object.keys(env).filter((key) => key.toUpperCase() === 'NO_PROXY').sort();
    assert.deepEqual(keys, ['NO_PROXY', 'no_proxy']);
    assert.equal(env.NO_PROXY, 'corp.example,localhost,.lan,other.example,127.0.0.1');
    assert.equal(env.no_proxy, env.NO_PROXY);
    assert.deepEqual(baseEnv, { NO_PROXY: 'corp.example', no_proxy: 'localhost,.lan', No_Proxy: 'other.example' });
  });

  it('drops inherited legacy model-cache variables so downloads stay in the data root', () => {
    const baseEnv = {
      TRANSFORMERS_CACHE: '/elsewhere/a',
      transformers_cache: '/elsewhere/b',
      PYTORCH_TRANSFORMERS_CACHE: '/elsewhere/c',
      PYTORCH_PRETRAINED_BERT_CACHE: '/elsewhere/d',
      HUGGINGFACE_HUB_CACHE: '/elsewhere/e',
      HF_HOME: '/elsewhere/f'
    };
    const env = buildBackendEnv(launchOptions({ baseEnv }));
    const legacy = Object.keys(env).filter((key) => /^(PYTORCH_)?(TRANSFORMERS|PRETRAINED_BERT|HUGGINGFACE_HUB)_CACHE$/i.test(key));
    assert.deepEqual(legacy, []);
    assert.equal(env.HF_HOME, '/data/root/models');
    assert.equal(env.HF_HUB_CACHE, '/data/root/models');
  });

  it('adds launch extras and the mock port only for the mock', () => {
    const real = buildBackendEnv(launchOptions({ launchEnv: { DEEPSEEK_OCR_GPU_TARGET: 'mps' } }));
    assert.equal(real.DEEPSEEK_OCR_GPU_TARGET, 'mps');
    assert.equal(real.MOCK_BACKEND_PORT, undefined);
    const mock = buildBackendEnv(launchOptions({ launchEnv: { ELECTRON_RUN_AS_NODE: '1' }, mock: true }));
    assert.equal(mock.ELECTRON_RUN_AS_NODE, '1');
    assert.equal(mock.MOCK_BACKEND_PORT, '54321');
  });
});

describe('createBackendClient', () => {
  const seen = [];
  let backend;
  let backendPort;
  let elsewhere;
  let elsewherePort;
  let savedProxy;

  before(async () => {
    elsewhere = http.createServer((req, res) => {
      seen.push({ server: 'elsewhere', url: req.url, token: req.headers['x-deepseek-token'] });
      res.end('stolen');
    });
    elsewherePort = await listen(elsewhere);
    backend = http.createServer((req, res) => {
      seen.push({ server: 'backend', url: req.url, token: req.headers['x-deepseek-token'] });
      if (req.url === '/redirect') {
        res.writeHead(302, { Location: `http://${BACKEND_HOST}:${elsewherePort}/collect` });
        res.end();
        return;
      }
      res.setHeader('Content-Type', 'application/json');
      res.end(JSON.stringify({ status: 'ok' }));
    });
    backendPort = await listen(backend);
    savedProxy = { HTTP_PROXY: process.env.HTTP_PROXY, http_proxy: process.env.http_proxy };
    // A proxy that would refuse every connection: the client must not use it.
    process.env.HTTP_PROXY = `http://${BACKEND_HOST}:9`;
    process.env.http_proxy = `http://${BACKEND_HOST}:9`;
  });

  after(async () => {
    for (const [key, value] of Object.entries(savedProxy)) {
      if (value === undefined) {
        delete process.env[key];
      } else {
        process.env[key] = value;
      }
    }
    await close(backend);
    await close(elsewhere);
  });

  it('is configured for loopback, no proxy and no redirects', () => {
    const client = createBackendClient({ port: 5555, token: 'secret-token' });
    assert.equal(client.defaults.baseURL, 'http://127.0.0.1:5555');
    assert.equal(client.defaults.proxy, false);
    assert.equal(client.defaults.maxRedirects, 0);
    assert.equal(client.defaults.headers[API_TOKEN_HEADER], 'secret-token');
  });

  it('sends the token and ignores HTTP_PROXY', async () => {
    const client = createBackendClient({ port: backendPort, token: 'secret-token' });
    const response = await client.get('/health');
    assert.deepEqual(response.data, { status: 'ok' });
    assert.deepEqual(seen.at(-1), { server: 'backend', url: '/health', token: 'secret-token' });
  });

  it('does not follow a redirect with the token', async () => {
    const client = createBackendClient({ port: backendPort, token: 'secret-token' });
    await assert.rejects(client.get('/redirect'), (error) => error.response?.status === 302);
    assert.equal(seen.some((entry) => entry.server === 'elsewhere'), false);
  });
});

describe('evaluateHealth', () => {
  const instance = '11111111-1111-4111-8111-111111111111';

  it('is ready only for an ok status with this instance', () => {
    assert.equal(evaluateHealth({ status: 'ok', instance }, instance), 'ready');
  });

  it('reports another or a missing instance as foreign', () => {
    assert.equal(evaluateHealth({ status: 'ok', instance: 'other' }, instance), 'foreign');
    assert.equal(evaluateHealth({ status: 'ok' }, instance), 'foreign');
  });

  it('keeps waiting for anything that is not an ok status', () => {
    for (const data of [null, undefined, 'ok', [], {}, { status: 'loading', instance }]) {
      assert.equal(evaluateHealth(data, instance), 'starting');
    }
  });
});

describe('describeExitStatus', () => {
  it('names the exit code or the signal', () => {
    assert.equal(describeExitStatus({ code: 0, signal: null }), 'exit code 0');
    assert.equal(describeExitStatus({ code: 3 }), 'exit code 3');
    assert.equal(describeExitStatus({ code: null, signal: 'SIGKILL' }), 'signal SIGKILL');
    assert.equal(describeExitStatus({}), 'unknown exit status');
    assert.equal(describeExitStatus(), 'unknown exit status');
  });
});

describe('describeStartupExit', () => {
  it('classifies a process that could not be spawned', () => {
    assert.deepEqual(describeStartupExit({ spawnError: 'spawn python3 ENOENT' }), {
      kind: 'spawn',
      message: 'The OCR backend could not be started: spawn python3 ENOENT'
    });
  });

  it('classifies bind failures by exit code or marker line', () => {
    assert.deepEqual(describeStartupExit({ code: BIND_ERROR_EXIT_CODE }), {
      kind: 'bind',
      message: 'The OCR backend could not listen on a local port.'
    });
    const stderrTail = 'INFO starting\nDEEPSEEK_OCR_BIND_ERROR: [Errno 48] Address already in use\n';
    assert.deepEqual(describeStartupExit({ code: 1, stderrTail }), {
      kind: 'bind',
      message: 'The OCR backend could not listen on a local port ([Errno 48] Address already in use).'
    });
  });

  it('quotes the failing import', () => {
    const stderrTail = [
      'Traceback (most recent call last):',
      '  File "ocr_server.py", line 10, in <module>',
      "ModuleNotFoundError: No module named 'flask'"
    ].join('\n');
    assert.deepEqual(describeStartupExit({ code: 1, stderrTail }), {
      kind: 'import',
      message: "The OCR backend could not load its Python packages: ModuleNotFoundError: No module named 'flask'"
    });
    assert.equal(
      describeStartupExit({ code: 1, stderrTail: 'ImportError: DLL load failed while importing _C' }).kind,
      'import'
    );
  });

  it('reports anything else with its exit status', () => {
    assert.deepEqual(describeStartupExit({ code: null, signal: 'SIGSEGV', stderrTail: 'Segmentation fault' }), {
      kind: 'other',
      message: 'The OCR backend exited during startup (signal SIGSEGV).'
    });
  });
});

describe('tailLines and createTextTail', () => {
  it('keeps the last non-empty lines', () => {
    assert.equal(tailLines('a\n\nb\r\nc\n  \nd\n', 2), 'c\nd');
    assert.equal(tailLines(''), '');
  });

  it('keeps the last characters of a stream', () => {
    const tail = createTextTail(5);
    tail.append('abc');
    tail.append('defg');
    assert.equal(tail.toString(), 'cdefg');
  });
});

describe('createLineSplitter', () => {
  function split(chunks, maxLineChars) {
    const lines = [];
    const splitter = createLineSplitter((line) => lines.push(line), maxLineChars);
    chunks.forEach((chunk) => splitter.push(chunk));
    splitter.flush();
    return lines;
  }

  it('joins lines split across chunks and skips blank lines', () => {
    assert.deepEqual(split(['Processing rep', 'ort.pdf\nnext li', 'ne\n\n', 'last']), [
      'Processing report.pdf',
      'next line',
      'last'
    ]);
  });

  it('handles CRLF, also split across chunks', () => {
    assert.deepEqual(split(['one\r', '\ntwo\r\n']), ['one', 'two']);
  });

  it('keeps only the final state of a redrawn progress line', () => {
    assert.deepEqual(split(['Downloading 10%\rDownloading 50%', '\rDownloading 100%\n']), ['Downloading 100%']);
  });

  it('emits overlong lines in pieces', () => {
    assert.deepEqual(split(['abcdefgh', 'ij\n'], 5), ['abcdefgh', 'ij']);
  });
});
