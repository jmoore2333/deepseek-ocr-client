// The diagnostics bundle states its contents before saving and leaves out
// document names, document text and the backend token.
const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');
const JSZip = require('jszip');
const { test, expect } = require('@playwright/test');
const {
  APP_ROOT,
  PNG_1X1,
  createIsolatedProfile,
  invokeIpc,
  launchApp,
  readDiscoveryFile,
  removeIsolatedProfile
} = require('./helpers');

const DOCUMENT_STEM = 'Confidential Merger Plan';
// Part of the mock's token stream (what the model prints while it generates).
const DOCUMENT_TEXT = 'synthetic OCR response';

// Replace the dialogs with stubs that record their options and answer.
function stubDiagnosticsDialogs(electronApp, { includeLogs, filePath }) {
  return electronApp.evaluate(({ dialog }, answers) => {
    global.__dialogCalls = [];
    dialog.showMessageBox = async (...args) => {
      global.__dialogCalls.push({ type: 'message', options: args[args.length - 1] });
      return { response: 0, checkboxChecked: answers.includeLogs };
    };
    dialog.showSaveDialog = async (...args) => {
      global.__dialogCalls.push({ type: 'save', options: args[args.length - 1] });
      return { canceled: false, filePath: answers.filePath };
    };
  }, { includeLogs, filePath });
}

// HEAD of the checkout the app runs from, or null when git cannot tell (no git,
// or a source folder without its own .git), which is what the app then reports.
function checkoutHead() {
  if (!fs.existsSync(path.join(APP_ROOT, '.git'))) return null;
  const result = spawnSync('git', ['rev-parse', '--show-toplevel', 'HEAD'], { cwd: APP_ROOT, encoding: 'utf8' });
  if (result.status !== 0) return null;
  const [topLevel, head] = result.stdout.trim().split(/\r?\n/);
  return fs.realpathSync(topLevel).toLowerCase() === fs.realpathSync(APP_ROOT).toLowerCase() ? head : null;
}

async function readBundle(filePath) {
  const zip = await JSZip.loadAsync(fs.readFileSync(filePath));
  const entries = {};
  for (const name of Object.keys(zip.files)) {
    entries[name] = await zip.file(name).async('string');
  }
  return entries;
}

test.describe('Diagnostics privacy', () => {
  let electronApp;
  let window;
  let profile;

  test.beforeEach(() => {
    profile = createIsolatedProfile();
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
  });

  test('the bundle states its contents and hides names, text and the token', async () => {
    const documentDir = path.join(profile.root, 'documents');
    fs.mkdirSync(documentDir);
    const documentPath = path.join(documentDir, `${DOCUMENT_STEM}.png`);
    fs.writeFileSync(documentPath, PNG_1X1);
    ({ electronApp, window } = await launchApp(profile));
    const { token } = readDiscoveryFile(profile.userDataDir);

    const ocr = await invokeIpc(window, 'perform-ocr', {
      imagePath: documentPath,
      promptType: 'document',
      baseSize: 1024,
      imageSize: 640,
      cropMode: true
    });
    expect(ocr.success).toBe(true);
    expect(ocr.data.raw_tokens).toContain(DOCUMENT_TEXT);
    const queued = await invokeIpc(window, 'add-to-queue', {
      filePaths: [documentPath],
      promptType: 'document',
      baseSize: 1024,
      imageSize: 640,
      cropMode: true
    });
    expect(queued.success).toBe(true);
    expect((await invokeIpc(window, 'process-queue')).success).toBe(true);

    const bundlePath = path.join(profile.root, 'with-logs.zip');
    await stubDiagnosticsDialogs(electronApp, { includeLogs: true, filePath: bundlePath });
    const result = await window.evaluate(() => window.appAPI.exportDiagnostics());
    expect(result).toEqual({ success: true, filePath: bundlePath });

    // The contents are stated before the save dialog appears.
    const dialogCalls = await electronApp.evaluate(() => global.__dialogCalls);
    expect(dialogCalls.map((call) => call.type)).toEqual(['message', 'save']);
    expect(dialogCalls[0].options.detail).toContain('diagnostics.json');
    expect(dialogCalls[0].options.detail).toContain('main-logs.json');
    expect(dialogCalls[0].options.checkboxLabel).toBe('Include recent logs');

    const bundle = await readBundle(bundlePath);
    expect(Object.keys(bundle).sort()).toEqual(['backend-logs.txt', 'diagnostics.json', 'main-logs.json']);
    const everything = Object.values(bundle).join('\n');
    expect(everything).not.toContain(DOCUMENT_STEM);
    expect(everything).not.toContain(DOCUMENT_TEXT);
    expect(everything).not.toContain(token);
    // The backend's logs are there, with the document name replaced.
    expect(bundle['backend-logs.txt']).toMatch(/OCR request for <file:[0-9a-f]{8}>\.png/);
    expect(bundle['main-logs.json']).toMatch(/<file:[0-9a-f]{8}>\.png/);
    const diagnostics = JSON.parse(bundle['diagnostics.json']);
    expect(diagnostics.logsIncluded).toBe(true);
    // The version and the source it was built from: in a development run, this checkout.
    const head = checkoutHead();
    expect(diagnostics.app.version).toBe(require('../../package.json').version);
    expect(diagnostics.app.gitCommit).toBe(head);
    if (head) {
      expect(typeof diagnostics.app.gitDirty).toBe('boolean');
    } else {
      expect(diagnostics.app.gitDirty).toBeNull();
    }
    expect(diagnostics.backendDiagnostics.logs_tail).toBeUndefined();
    expect(diagnostics.backendDiagnostics.queue.items[0].filename).toMatch(/^<file:[0-9a-f]{8}>\.png$/);

    // Without "Include recent logs" only diagnostics.json is written.
    const withoutLogsPath = path.join(profile.root, 'without-logs.zip');
    await stubDiagnosticsDialogs(electronApp, { includeLogs: false, filePath: withoutLogsPath });
    expect((await window.evaluate(() => window.appAPI.exportDiagnostics())).success).toBe(true);
    const withoutLogs = await readBundle(withoutLogsPath);
    expect(Object.keys(withoutLogs)).toEqual(['diagnostics.json']);
    expect(JSON.parse(withoutLogs['diagnostics.json']).logsIncluded).toBe(false);
  });
});
