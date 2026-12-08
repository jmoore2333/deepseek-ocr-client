#!/usr/bin/env node
/* eslint-disable no-console */
// Launch smoke test for a packaged or installed build: starts the real executable
// and checks that it stays up, loads index.html in its window and exposes the
// preload bridge.
//
//   node scripts/test-packaged-launch.js --exe <path> [--timeout <seconds>] [--resources <dir>] [--no-sandbox]
//
// --exe         the app executable: /opt/DeepSeek-OCR-2 Client/deepseek-ocr-client
//               (deb), the .AppImage, dist/linux-unpacked/deepseek-ocr-client, or
//               <App>.app/Contents/MacOS/DeepSeek-OCR-2 Client.
// --resources   the build's resources directory; when given, the bundled
//               runtime/uv must run and match the pin in scripts/download-uv.sh.
// --no-sandbox  pass --no-sandbox to the app (only for AppImage runs on hosts that
//               restrict unprivileged user namespaces; the deb must not need it).
//
// The app is isolated from any real profile: a fresh --user-data-dir and
// DEEPSEEK_OCR_DATA_DIR under the system temp folder, both deleted afterwards, and
// every inherited DEEPSEEK_OCR_* / HF_* variable removed. It runs with
// DEEPSEEK_MOCK_BACKEND=1, so no Python environment or model is ever downloaded
// (packaged builds do not ship the mock backend, so its backend reports a startup
// error; the window, renderer and bridge are what this test checks).
const fs = require('fs');
const http = require('http');
const os = require('os');
const path = require('path');
const { spawn, spawnSync } = require('child_process');
const { inspectUvBinary, readPinnedUvVersion } = require('./lib/package-inspection');

const projectRoot = path.resolve(__dirname, '..');
const pkg = JSON.parse(fs.readFileSync(path.join(projectRoot, 'package.json'), 'utf8'));
const EXPECTED_TITLE = pkg.build.productName;
const DEVTOOLS_PATTERN = /DevTools listening on ws:\/\/127\.0\.0\.1:(\d+)\//;
const STAY_UP_MS = 5000;

function log(message) {
  console.log(`[packaged-launch] ${message}`);
}

function parseArgs(argv) {
  const options = { exe: null, resources: null, timeoutMs: 90000, noSandbox: false };
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === '--exe') options.exe = argv[++index];
    else if (arg === '--resources') options.resources = argv[++index];
    else if (arg === '--timeout') options.timeoutMs = Number(argv[++index]) * 1000;
    else if (arg === '--no-sandbox') options.noSandbox = true;
    else throw new Error(`unknown argument ${arg}`);
  }
  if (!options.exe) throw new Error('pass --exe <path to the app executable>');
  if (!Number.isFinite(options.timeoutMs) || options.timeoutMs <= 0) throw new Error('--timeout must be a positive number');
  return options;
}

function isolatedEnv(userDataDir, dataDir) {
  const env = {};
  for (const [key, value] of Object.entries(process.env)) {
    if (/^(DEEPSEEK_|HF_|ELECTRON_|TRANSFORMERS_|PYTORCH_)/.test(key)) continue;
    env[key] = value;
  }
  return {
    ...env,
    DEEPSEEK_OCR_DATA_DIR: dataDir,
    DEEPSEEK_MOCK_BACKEND: '1',
    ELECTRON_ENABLE_LOGGING: '1',
    // Never shown or focused (main.js), so the check does not take over the screen.
    DEEPSEEK_OCR_BACKGROUND_WINDOW: '1'
  };
}

function getJson(port, pathname) {
  return new Promise((resolve, reject) => {
    const request = http.get({ host: '127.0.0.1', port, path: pathname, timeout: 5000 }, (response) => {
      let body = '';
      response.setEncoding('utf8');
      response.on('data', (chunk) => {
        body += chunk;
      });
      response.on('end', () => {
        try {
          resolve(JSON.parse(body));
        } catch (error) {
          reject(new Error(`invalid JSON from DevTools ${pathname}: ${error.message}`));
        }
      });
    });
    request.on('timeout', () => request.destroy(new Error(`DevTools ${pathname} timed out`)));
    request.on('error', reject);
  });
}

// Evaluates an expression in the page over the Chrome DevTools Protocol.
function evaluateInPage(webSocketUrl, expression) {
  return new Promise((resolve, reject) => {
    if (typeof WebSocket !== 'function') {
      reject(new Error('this Node.js has no global WebSocket (Node 22 or newer is required)'));
      return;
    }
    const socket = new WebSocket(webSocketUrl);
    const timer = setTimeout(() => {
      socket.close();
      reject(new Error('Runtime.evaluate timed out'));
    }, 10000);
    socket.addEventListener('open', () => {
      socket.send(JSON.stringify({ id: 1, method: 'Runtime.evaluate', params: { expression, returnByValue: true } }));
    });
    socket.addEventListener('message', (event) => {
      const message = JSON.parse(event.data);
      if (message.id !== 1) return;
      clearTimeout(timer);
      socket.close();
      if (message.error || message.result.exceptionDetails) {
        reject(new Error(`Runtime.evaluate failed: ${JSON.stringify(message.error || message.result.exceptionDetails)}`));
      } else {
        resolve(message.result.result.value);
      }
    });
    socket.addEventListener('error', () => {
      clearTimeout(timer);
      reject(new Error('could not connect to the page over DevTools'));
    });
  });
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function stopApp(child) {
  return new Promise((resolve) => {
    if (child.exitCode !== null || child.signalCode !== null) {
      resolve();
      return;
    }
    const signal = (name) => {
      try {
        // Stop the app's helpers and backend too: the whole process tree on Windows,
        // the app's own process group elsewhere.
        if (process.platform === 'win32') {
          spawnSync('taskkill', ['/PID', String(child.pid), '/T', ...(name === 'SIGKILL' ? ['/F'] : [])], { stdio: 'ignore' });
        } else {
          process.kill(-child.pid, name);
        }
      } catch (error) {
        if (error.code !== 'ESRCH') console.warn(`[packaged-launch] could not send ${name}: ${error.message}`);
      }
    };
    const forceTimer = setTimeout(() => signal('SIGKILL'), 10000);
    child.once('exit', () => {
      clearTimeout(forceTimer);
      resolve();
    });
    signal('SIGTERM');
  });
}

async function waitForWindow(state, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  let lastError = null;
  while (Date.now() < deadline) {
    if (state.exit) {
      throw new Error(`the app exited early (${state.exit}) before showing its window`);
    }
    if (state.port) {
      try {
        const targets = await getJson(state.port, '/json/list');
        const page = targets.find((target) => target.type === 'page' && /\/index\.html(\?|#|$)/.test(target.url));
        if (page && page.title === EXPECTED_TITLE) return page;
        lastError = new Error(`no page titled "${EXPECTED_TITLE}" yet (targets: ${targets.map((t) => `${t.type} ${t.title}`).join('; ') || 'none'})`);
      } catch (error) {
        lastError = error;
      }
    }
    await sleep(500);
  }
  throw new Error(`timed out after ${timeoutMs / 1000}s waiting for the window${lastError ? `: ${lastError.message}` : ''}`);
}

async function main() {
  const options = parseArgs(process.argv.slice(2));
  const exe = path.resolve(options.exe);
  if (!fs.existsSync(exe)) throw new Error(`executable not found: ${exe}`);

  const failures = [];
  if (options.resources) {
    const resources = path.resolve(options.resources);
    const uvName = process.platform === 'win32' ? 'uv.exe' : 'uv';
    const pin = readPinnedUvVersion(projectRoot, process.platform);
    pin.warnings.forEach((warning) => console.warn(`[packaged-launch] warning: ${warning}`));
    const uv = inspectUvBinary({
      filePath: path.join(resources, 'runtime', uvName),
      label: `resources/runtime/${uvName}`,
      platform: process.platform,
      arch: process.arch,
      pinnedVersion: pin.version,
      execute: true
    });
    uv.notes.forEach(log);
    failures.push(...uv.problems);
  }

  const scratch = fs.mkdtempSync(path.join(os.tmpdir(), 'deepseek-ocr-packaged-launch-'));
  const userDataDir = path.join(scratch, 'user-data');
  const dataDir = path.join(scratch, 'data');
  fs.mkdirSync(userDataDir);
  fs.mkdirSync(dataDir);

  const args = [`--user-data-dir=${userDataDir}`, '--remote-debugging-port=0'];
  if (options.noSandbox) args.push('--no-sandbox');
  log(`launching ${exe} ${args.join(' ')}`);
  const child = spawn(exe, args, {
    env: isolatedEnv(userDataDir, dataDir),
    stdio: ['ignore', 'pipe', 'pipe'],
    detached: process.platform !== 'win32'
  });
  const state = { port: null, exit: null, output: '' };
  const onOutput = (chunk) => {
    const text = chunk.toString();
    state.output = (state.output + text).slice(-20000);
    const match = DEVTOOLS_PATTERN.exec(state.output);
    if (match && !state.port) state.port = Number(match[1]);
  };
  child.stdout.on('data', onOutput);
  child.stderr.on('data', onOutput);
  child.on('error', (error) => {
    state.exit = `spawn error: ${error.message}`;
  });
  child.on('exit', (code, signal) => {
    state.exit = signal ? `signal ${signal}` : `exit code ${code}`;
  });

  try {
    const page = await waitForWindow(state, options.timeoutMs);
    log(`window loaded: "${page.title}" (${page.url})`);
    const bridge = await evaluateInPage(page.webSocketDebuggerUrl, 'typeof window.appAPI');
    if (bridge !== 'object') failures.push(`window.appAPI is ${bridge}: the preload bridge did not load`);
    else log('preload bridge window.appAPI is present');
    await sleep(STAY_UP_MS);
    if (state.exit) failures.push(`the app exited (${state.exit}) within ${STAY_UP_MS / 1000}s of showing its window`);
    if (!fs.existsSync(path.join(userDataDir, 'electron-session'))) {
      failures.push('the app did not use the isolated --user-data-dir (no electron-session folder in it)');
    }
  } catch (error) {
    failures.push(error.message);
  } finally {
    await stopApp(child);
    fs.rmSync(scratch, { recursive: true, force: true, maxRetries: 5, retryDelay: 500 });
  }

  if (failures.length) {
    console.error('[packaged-launch] app output (last lines):');
    console.error(state.output.split('\n').slice(-40).join('\n'));
    failures.forEach((failure) => console.error(`[packaged-launch] FAIL: ${failure}`));
    process.exit(1);
  }
  log('Packaged launch smoke test passed.');
}

main().catch((error) => {
  console.error(`[packaged-launch] FAIL: ${error.message}`);
  process.exit(1);
});
