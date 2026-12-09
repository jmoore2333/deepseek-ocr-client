// Backend connection contract: per-launch port, token and instance id,
// identity-checked readiness, unexpected exits, restarts and the macOS
// window lifecycle. All launches use the mock backend in a temporary profile.
const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');
const { test, expect } = require('@playwright/test');
const {
  PNG_1X1,
  createFixtures,
  createIsolatedProfile,
  getDiscoveryFilePath,
  httpGet,
  invokeIpc,
  isProcessAlive,
  launchApp,
  readDiscoveryFile,
  removeDirQuietly,
  removeIsolatedProfile,
  waitForConnected,
  waitForStartupState,
  writeFileEnsuringDir
} = require('./helpers');

const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;

function recordBackendStates(window) {
  return window.evaluate(() => {
    window.__backendStates = [];
    window.appAPI.onBackendState((payload) => window.__backendStates.push(payload.state));
  });
}

test.describe('Backend connection contract', () => {
  let electronApp;
  let window;
  let profile;
  let fixtures;

  test.beforeEach(() => {
    profile = createIsolatedProfile();
    fixtures = createFixtures();
  });

  test.afterEach(async () => {
    if (electronApp) {
      await electronApp.close().catch(() => {});
      electronApp = null;
    }
    if (profile) {
      removeIsolatedProfile(profile);
      profile = null;
    }
    if (fixtures) {
      removeDirQuietly(fixtures.dir);
      fixtures = null;
    }
  });

  test('runs the backend on a per-launch port with a token it enforces', async () => {
    ({ electronApp, window } = await launchApp(profile));

    const record = readDiscoveryFile(profile.userDataDir);
    expect(record.schema).toBe(1);
    expect(record.url).toBe(`http://127.0.0.1:${record.port}`);
    expect(record.port).not.toBe(5000);
    expect(record.token).toMatch(/^[0-9a-f]{64}$/);
    expect(record.instance).toMatch(UUID_PATTERN);
    if (process.platform !== 'win32') {
      expect(fs.statSync(getDiscoveryFilePath(profile.userDataDir)).mode & 0o777).toBe(0o600);
      // The token reaches the backend through its environment, never its command line.
      const commandLine = spawnSync('ps', ['-ww', '-o', 'command=', '-p', String(record.pid)], { encoding: 'utf-8' });
      expect(commandLine.stdout).toContain('mock_backend.js');
      expect(commandLine.stdout).not.toContain(record.token);
    }

    // Main talks to it with the token and checks the instance id.
    const status = await window.evaluate(() => window.appAPI.checkServerStatus());
    expect(status.success).toBe(true);
    expect(status.data.instance).toBe(record.instance);
    const backendState = await window.evaluate(() => window.appAPI.getBackendState());
    expect(backendState.state).toBe('ready');

    // Anyone else is turned away: no token, a browser (Origin) or a foreign Host.
    const token = { 'X-DeepSeek-Token': record.token };
    expect((await httpGet(record.port, '/health')).status).toBe(401);
    expect((await httpGet(record.port, '/health', { 'X-DeepSeek-Token': 'f'.repeat(64) })).status).toBe(401);
    expect((await httpGet(record.port, '/health', { ...token, Origin: 'null' })).status).toBe(403);
    expect((await httpGet(record.port, '/health', { ...token, Host: 'attacker.example' })).status).toBe(403);
    const health = await httpGet(record.port, '/health', token);
    expect(health.status).toBe(200);
    expect(health.headers['cache-control']).toBe('no-store');
    expect(health.headers['x-content-type-options']).toBe('nosniff');
    expect(health.headers['access-control-allow-origin']).toBeUndefined();

    // Quitting stops the backend and removes the discovery file.
    await electronApp.close();
    electronApp = null;
    await expect.poll(() => isProcessAlive(record.pid), { timeout: 10000 }).toBe(false);
    expect(fs.existsSync(getDiscoveryFilePath(profile.userDataDir))).toBe(false);
  });

  test('backend traffic ignores HTTP(S)_PROXY', async () => {
    const deadProxy = 'http://127.0.0.1:9';
    const figuresDir = path.join(profile.root, 'figures');
    writeFileEnsuringDir(path.join(figuresDir, 'figure.png'), PNG_1X1);
    ({ electronApp, window } = await launchApp({
      ...profile,
      env: {
        MOCK_DOCUMENT_FIGURES_DIR: figuresDir,
        HTTP_PROXY: deadProxy,
        HTTPS_PROXY: deadProxy,
        http_proxy: deadProxy,
        https_proxy: deadProxy,
        NO_PROXY: '',
        no_proxy: ''
      }
    }));

    const ocr = await invokeIpc(window, 'perform-ocr', {
      imagePath: fixtures.imagePath,
      promptType: 'document',
      baseSize: 1024,
      imageSize: 640,
      cropMode: true
    });
    expect(ocr.success).toBe(true);
    // The run's figure comes through the ocr-backend: scheme, which talks to the backend directly too.
    expect(ocr.data.figures).toEqual(['images/figure.png']);
    const figureWidth = await window.evaluate((runFolder) => new Promise((resolve) => {
      const image = new Image();
      image.onload = () => resolve(image.naturalWidth);
      image.onerror = () => resolve(-1);
      image.src = `ocr-backend://local/outputs/${runFolder}/images/figure.png?t=${Date.now()}`;
    }), ocr.data.run_folder);
    expect(figureWidth).toBe(1);
  });

  test('refuses a backend whose /health reports another instance', async () => {
    ({ electronApp, window } = await launchApp({ ...profile, env: { MOCK_WRONG_INSTANCE: '1' }, waitForReady: false }));

    await waitForStartupState(window, 'error');
    await expect(window.locator('#startup-panel')).toHaveAttribute('data-state', 'error');
    await expect(window.locator('#startup-message')).toContainText('unexpected instance id');
    const backendState = await window.evaluate(() => window.appAPI.getBackendState());
    expect(backendState.state).toBe('error');
    const status = await window.evaluate(() => window.appAPI.checkServerStatus());
    expect(status.success).toBe(false);
    // Neither attempt is left running.
    expect(fs.existsSync(getDiscoveryFilePath(profile.userDataDir))).toBe(false);
  });

  test('sends nothing to the port until the backend has announced it owns it', async () => {
    // Something listens on the port before the backend's discovery file names it: that could be
    // another program that took the port first, and it must never see the token.
    const earlyLog = path.join(profile.root, 'early-requests.log');
    ({ electronApp, window } = await launchApp({
      ...profile,
      env: { MOCK_DISCOVERY_DELAY_MS: '2000', MOCK_EARLY_REQUEST_LOG_FILE: earlyLog }
    }));

    expect((await window.evaluate(() => window.appAPI.checkServerStatus())).success).toBe(true);
    expect(fs.existsSync(earlyLog) ? fs.readFileSync(earlyLog, 'utf-8') : '').toBe('');
  });

  test('explains an early backend exit at once, and a restart recovers', async () => {
    const marker = path.join(profile.root, 'import-error-once');
    const startedAt = Date.now();
    ({ electronApp, window } = await launchApp({ ...profile, env: { MOCK_IMPORT_ERROR_ONCE_FILE: marker }, waitForReady: false }));

    await waitForStartupState(window, 'error', 15000);
    expect(Date.now() - startedAt).toBeLessThan(15000);
    await expect(window.locator('#startup-message')).toContainText(
      "could not load its Python packages: ModuleNotFoundError: No module named 'flask'"
    );
    const failed = await window.evaluate(() => window.appAPI.getBackendState());
    expect(failed).toMatchObject({ state: 'error', code: 1 });
    expect(failed.stderrTail).toContain('Traceback (most recent call last):');

    const restart = await window.evaluate(() => window.appAPI.restartBackend());
    expect(restart.success).toBe(true);
    await waitForStartupState(window, 'ready');
    await expect(window.locator('#startup-panel')).toHaveAttribute('data-state', 'ready');
    expect((await window.evaluate(() => window.appAPI.checkServerStatus())).success).toBe(true);
  });

  test('retries on a new port when the backend cannot bind', async () => {
    const marker = path.join(profile.root, 'bind-error-once');
    ({ electronApp, window } = await launchApp({ ...profile, env: { MOCK_BIND_ERROR_ONCE_FILE: marker } }));

    expect(fs.existsSync(marker)).toBe(true);
    const status = await window.evaluate(() => window.appAPI.checkServerStatus());
    expect(status.success).toBe(true);
    expect(status.data.instance).toBe(readDiscoveryFile(profile.userDataDir).instance);
  });

  test('reports an unexpected backend exit and restarts with a new identity', async () => {
    ({ electronApp, window } = await launchApp(profile));
    await recordBackendStates(window);
    const first = readDiscoveryFile(profile.userDataDir);

    process.kill(first.pid, 'SIGKILL');

    await expect.poll(() => window.evaluate(() => window.__backendStates)).toContain('exited');
    const exited = await window.evaluate(() => window.appAPI.getBackendState());
    expect(exited.state).toBe('exited');
    expect(exited.message).toContain('stopped unexpectedly');
    // The killed backend could not clean up; main removed its discovery file.
    expect(fs.existsSync(getDiscoveryFilePath(profile.userDataDir))).toBe(false);
    expect((await window.evaluate(() => window.appAPI.checkServerStatus())).success).toBe(false);
    expect((await window.evaluate(() => window.appAPI.getProgress())).status).toBe('unavailable');

    const restart = await window.evaluate(() => window.appAPI.restartBackend());
    expect(restart.success).toBe(true);
    expect(restart.data.state).toBe('ready');
    expect(await window.evaluate(() => window.__backendStates)).toEqual(['exited', 'restarting', 'ready']);

    const second = readDiscoveryFile(profile.userDataDir);
    expect(second.pid).not.toBe(first.pid);
    expect(second.instance).not.toBe(first.instance);
    expect(second.token).not.toBe(first.token);
    // The old token is worthless against the new backend.
    expect((await httpGet(second.port, '/health', { 'X-DeepSeek-Token': first.token })).status).toBe(401);

    const ocr = await invokeIpc(window, 'perform-ocr', {
      imagePath: fixtures.imagePath,
      promptType: 'document',
      baseSize: 1024,
      imageSize: 640,
      cropMode: true
    });
    expect(ocr.success).toBe(true);
    expect(ocr.data.status).toBe('success');
  });

  test('on macOS, closing the window keeps the backend and activation restores a working window', async () => {
    test.skip(process.platform !== 'darwin', 'macOS keeps the app running without windows');
    ({ electronApp, window } = await launchApp(profile));
    const before = readDiscoveryFile(profile.userDataDir);

    await electronApp.evaluate(({ BrowserWindow }) => {
      BrowserWindow.getAllWindows().forEach((browserWindow) => browserWindow.close());
    });
    await expect.poll(() => electronApp.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().length)).toBe(0);
    // Give a (wrong) quit or backend stop a moment to happen.
    await new Promise((resolve) => setTimeout(resolve, 1000));
    expect(isProcessAlive(before.pid)).toBe(true);
    expect(readDiscoveryFile(profile.userDataDir).instance).toBe(before.instance);

    const reopenedPromise = electronApp.waitForEvent('window');
    await electronApp.evaluate(({ app }) => {
      app.emit('activate');
    });
    const reopened = await reopenedPromise;
    await waitForConnected(reopened);

    const status = await reopened.evaluate(() => window.appAPI.checkServerStatus());
    expect(status.success).toBe(true);
    expect(status.data.instance).toBe(before.instance);
    expect(await electronApp.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().length)).toBe(1);
  });
});
