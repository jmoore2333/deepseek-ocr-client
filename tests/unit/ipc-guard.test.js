'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { describe, it } = require('node:test');

const {
  CHANNEL_RULES,
  FILE_NOT_CHOSEN_ERROR,
  FOLDER_NOT_CHOSEN_ERROR,
  MAX_PATHS_PER_CALL,
  NO_FILES_ERROR,
  createApprovedPaths,
  createIpcGuard,
  describeUntrustedSender
} = require('../../lib/ipc-guard');

const APP_ROOT = '/Applications/DeepSeek.app/Contents/Resources/app.asar';
const APP_URL = `file://${APP_ROOT}/index.html`;
const WIN_APP_ROOT = 'C:\\Program Files\\DeepSeek\\resources\\app.asar';
const WIN_APP_URL = 'file:///C:/Program%20Files/DeepSeek/resources/app.asar/index.html';
const OUTPUTS_DIR = '/data/ocr/outputs';
const INPUT_EXTENSIONS = ['.png', '.jpg', '.jpeg', '.pdf'];

// The channels main.js registers. A channel added there needs a rule in
// lib/ipc-guard.js, and every rule should belong to a registered channel.
const MAIN_SOURCE = fs.readFileSync(path.join(__dirname, '..', '..', 'main.js'), 'utf-8');
const REGISTERED_CHANNELS = [...MAIN_SOURCE.matchAll(/handleIpc\('([a-z0-9-]+)'/g)].map((match) => match[1]);

function createFrame({ url = APP_URL, processId = 1, routingId = 1, parent = null } = {}) {
  return { url, processId, routingId, parent };
}

function createWebContents({ url = APP_URL } = {}) {
  const webContents = {
    destroyed: false,
    isDestroyed() {
      return this.destroyed;
    }
  };
  webContents.mainFrame = createFrame({ url });
  return webContents;
}

function createHarness({ platform = 'darwin', appRoot = APP_ROOT, appUrl = APP_URL, statSync, files = {} } = {}) {
  const handlers = new Map();
  const logs = [];
  const webContents = createWebContents({ url: appUrl });
  const ipcMain = {
    handle(channel, listener) {
      assert.equal(handlers.has(channel), false, `${channel} registered twice`);
      handlers.set(channel, listener);
    }
  };
  const guard = createIpcGuard({
    ipcMain,
    getTrustedWebContents: () => webContents,
    appRoot,
    getOutputsDir: () => OUTPUTS_DIR,
    inputExtensions: INPUT_EXTENSIONS,
    platform,
    statSync: statSync || ((filePath) => {
      if (!(filePath in files)) {
        const error = new Error(`ENOENT: ${filePath}`);
        error.code = 'ENOENT';
        throw error;
      }
      return { isFile: () => files[filePath] === 'file' };
    }),
    log: (level, message) => logs.push({ level, message })
  });
  const appEvent = () => ({ sender: webContents, senderFrame: webContents.mainFrame });
  // Register `channel` with a handler that records its arguments and returns `result`.
  const register = (channel, result = { success: true }) => {
    const calls = [];
    guard.handle(channel, async (event, ...args) => {
      calls.push(args);
      return typeof result === 'function' ? result(...args) : result;
    });
    return calls;
  };
  const call = (channel, ...args) => handlers.get(channel)(appEvent(), ...args);
  const callAs = (event, channel, ...args) => handlers.get(channel)(event, ...args);
  return { guard, webContents, handlers, logs, register, call, callAs, appEvent };
}

describe('createIpcGuard registration', () => {
  it('has a rule for every channel main.js registers', () => {
    assert.ok(REGISTERED_CHANNELS.length >= 30, 'main.js registers its channels with handleIpc(...)');
    assert.equal(new Set(REGISTERED_CHANNELS).size, REGISTERED_CHANNELS.length, 'no channel is registered twice');
    assert.doesNotMatch(MAIN_SOURCE, /ipcMain\.handle\(/, 'every channel goes through the guard');
    for (const channel of REGISTERED_CHANNELS) {
      assert.ok(Object.prototype.hasOwnProperty.call(CHANNEL_RULES, channel), channel);
    }
    assert.deepEqual(Object.keys(CHANNEL_RULES).sort(), [...REGISTERED_CHANNELS].sort());
  });

  it('refuses to register a channel without a rule', () => {
    const { guard } = createHarness();
    assert.throws(() => guard.handle('read-any-file', async () => ({})), /has no rule in lib\/ipc-guard\.js/);
    assert.throws(() => guard.handle('toString', async () => ({})), /has no rule/);
    assert.throws(() => guard.handle('__proto__', async () => ({})), /has no rule/);
  });
});

describe('describeUntrustedSender', () => {
  const options = (trustedWebContents) => ({ trustedWebContents, appRoot: APP_ROOT, platform: 'darwin' });

  it('accepts the main frame of the app window on index.html', () => {
    const webContents = createWebContents();
    assert.equal(describeUntrustedSender({ sender: webContents, senderFrame: webContents.mainFrame }, options(webContents)), null);
    const withFragment = createWebContents({ url: `${APP_URL}#queue` });
    assert.equal(describeUntrustedSender({ sender: withFragment, senderFrame: withFragment.mainFrame }, options(withFragment)), null);
  });

  it('refuses when the app window is gone', () => {
    const webContents = createWebContents();
    const event = { sender: webContents, senderFrame: webContents.mainFrame };
    assert.match(describeUntrustedSender(event, options(null)), /not open/);
    webContents.destroyed = true;
    assert.match(describeUntrustedSender(event, options(webContents)), /not open/);
  });

  it('refuses other windows and webContents', () => {
    const webContents = createWebContents();
    const other = createWebContents();
    assert.match(describeUntrustedSender({ sender: other, senderFrame: other.mainFrame }, options(webContents)), /not sent by the app window/);
    assert.match(describeUntrustedSender(null, options(webContents)), /not sent by the app window/);
  });

  it('refuses sub-frames, including srcdoc frames and frames that look like the app', () => {
    const webContents = createWebContents();
    const subframes = [
      createFrame({ url: 'about:srcdoc', routingId: 2, parent: webContents.mainFrame }),
      // Same URL as the app, but a child frame.
      createFrame({ url: APP_URL, routingId: 2, parent: webContents.mainFrame }),
      // A frame without a parent that is not the main frame (e.g. a stale frame).
      createFrame({ url: APP_URL, routingId: 7 }),
      createFrame({ url: APP_URL, processId: 9 })
    ];
    for (const senderFrame of subframes) {
      assert.match(describeUntrustedSender({ sender: webContents, senderFrame }, options(webContents)), /sub-frame/);
    }
  });

  it('refuses a missing or destroyed sending frame', () => {
    const webContents = createWebContents();
    assert.match(describeUntrustedSender({ sender: webContents, senderFrame: null }, options(webContents)), /frame is gone/);
    const throwing = {
      sender: webContents,
      get senderFrame() {
        throw new Error('Render frame was disposed');
      }
    };
    assert.match(describeUntrustedSender(throwing, options(webContents)), /frame is gone/);
  });

  it('refuses the main frame once it shows any other page', () => {
    for (const url of [
      'file:///tmp/index.html',
      `${APP_URL}?inject=1`,
      `file://${APP_ROOT}/other.html`,
      'https://example.invalid/',
      'data:text/html,<p>x</p>',
      'about:blank',
      'chrome-error://chromewebdata/'
    ]) {
      const webContents = createWebContents({ url });
      assert.match(
        describeUntrustedSender({ sender: webContents, senderFrame: webContents.mainFrame }, options(webContents)),
        /page other than the app/,
        url
      );
    }
  });
});

describe('createIpcGuard calls', () => {
  it('passes arguments through to channels without paths', async () => {
    const harness = createHarness();
    const calls = harness.register('load-model', { success: true, data: 'loaded' });
    assert.deepEqual(await harness.call('load-model', { quantization: '4bit' }), { success: true, data: 'loaded' });
    assert.deepEqual(calls, [[{ quantization: '4bit' }]]);
  });

  it('throws, logs and never runs the handler for an untrusted sender', async () => {
    const harness = createHarness();
    const calls = harness.register('get-progress');
    const subframe = createFrame({ url: 'about:srcdoc', routingId: 3, parent: harness.webContents.mainFrame });
    await assert.rejects(
      harness.callAs({ sender: harness.webContents, senderFrame: subframe }, 'get-progress'),
      /IPC "get-progress" refused: sent by a sub-frame/
    );
    assert.deepEqual(calls, []);
    assert.equal(harness.logs.length, 1);
    assert.equal(harness.logs[0].level, 'warn');
  });

  it('returns { success: false } without running the handler for invalid arguments', async () => {
    const harness = createHarness();
    const calls = harness.register('perform-ocr');
    assert.deepEqual(await harness.call('perform-ocr', { imagePath: '/Users/a/secret.png' }), {
      success: false,
      error: FILE_NOT_CHOSEN_ERROR
    });
    assert.deepEqual(await harness.call('perform-ocr', '/Users/a/secret.png'), { success: false, error: FILE_NOT_CHOSEN_ERROR });
    assert.deepEqual(await harness.call('perform-ocr'), { success: false, error: FILE_NOT_CHOSEN_ERROR });
    assert.deepEqual(calls, []);
  });

  it('approves dialog results, and only those', async () => {
    const harness = createHarness();
    const ocrCalls = harness.register('perform-ocr');
    harness.register('select-image', { success: true, filePath: '/Users/a/one.png' });
    harness.register('select-images', { success: true, filePaths: ['/Users/a/two.pdf', '/Users/a/three.jpg'] });

    await harness.call('select-image');
    await harness.call('select-images');
    for (const imagePath of ['/Users/a/one.png', '/Users/a/two.pdf', '/Users/a/three.jpg', '/Users/a/./x/../one.png']) {
      assert.equal((await harness.call('perform-ocr', { imagePath, promptType: 'document' })).success, true, imagePath);
    }
    for (const imagePath of ['/Users/a/four.png', '/Users/a', 'one.png', '/USERS/A/ONE.PNG']) {
      assert.equal((await harness.call('perform-ocr', { imagePath })).success, false, imagePath);
    }
    // Extra payload fields reach the handler unchanged.
    assert.deepEqual(ocrCalls[0], [{ imagePath: '/Users/a/one.png', promptType: 'document' }]);
  });

  it('approves nothing when a dialog is canceled', async () => {
    const harness = createHarness();
    harness.register('perform-ocr');
    harness.register('select-images', { success: false, canceled: true, filePaths: ['/Users/a/one.png'] });
    harness.register('select-folder', { success: false, folderPath: '/Users/a' });
    harness.register('list-folder-inputs', { success: true, filePaths: ['/Users/a/one.png'] });
    await harness.call('select-images');
    await harness.call('select-folder');
    assert.equal((await harness.call('perform-ocr', { imagePath: '/Users/a/one.png' })).success, false);
    assert.deepEqual(await harness.call('list-folder-inputs', '/Users/a'), { success: false, error: FOLDER_NOT_CHOSEN_ERROR });
  });

  it('lists only chosen folders and approves only files inside them', async () => {
    const harness = createHarness();
    harness.register('select-folder', { success: true, folderPath: '/Users/a/scans' });
    harness.register('list-folder-inputs', {
      success: true,
      filePaths: ['/Users/a/scans/p1.png', '/Users/a/scans/sub/p2.pdf', '/Users/a/elsewhere.png', '/Users/a/scans', '/Users/a/scans-old/p3.png']
    });
    const queueCalls = harness.register('add-to-queue');

    assert.deepEqual(await harness.call('list-folder-inputs', '/Users/a'), { success: false, error: FOLDER_NOT_CHOSEN_ERROR });
    await harness.call('select-folder');
    assert.equal((await harness.call('list-folder-inputs', '/Users/a/scans')).success, true);
    // A sub-folder of a chosen folder is not itself chosen.
    assert.equal((await harness.call('list-folder-inputs', '/Users/a/scans/sub')).success, false);

    assert.equal((await harness.call('add-to-queue', { filePaths: ['/Users/a/scans/p1.png', '/Users/a/scans/sub/p2.pdf'] })).success, true);
    for (const outside of ['/Users/a/elsewhere.png', '/Users/a/scans', '/Users/a/scans-old/p3.png']) {
      assert.deepEqual(await harness.call('add-to-queue', { filePaths: ['/Users/a/scans/p1.png', outside] }), {
        success: false,
        error: FILE_NOT_CHOSEN_ERROR
      }, outside);
    }
    assert.equal(queueCalls.length, 1);
  });

  it('checks the size and type of add-to-queue file lists', async () => {
    const harness = createHarness();
    const calls = harness.register('add-to-queue');
    for (const payload of [undefined, null, [], {}, { filePaths: [] }, { filePaths: '/Users/a/one.png' }]) {
      assert.deepEqual(await harness.call('add-to-queue', payload), { success: false, error: NO_FILES_ERROR });
    }
    // Too many files is its own error, not "no files" (review R5).
    const tooMany = await harness.call('add-to-queue', { filePaths: new Array(MAX_PATHS_PER_CALL + 1).fill('/Users/a/one.png') });
    assert.equal(tooMany.success, false);
    assert.notEqual(tooMany.error, NO_FILES_ERROR);
    assert.match(tooMany.error, new RegExp(`^Too many files at once: ${MAX_PATHS_PER_CALL + 1} were chosen, but at most ${MAX_PATHS_PER_CALL} `));
    assert.equal(calls.length, 0);
  });

  it('compares Windows paths case- and separator-insensitively', async () => {
    const harness = createHarness({ platform: 'win32', appRoot: WIN_APP_ROOT, appUrl: WIN_APP_URL });
    harness.register('select-images', { success: true, filePaths: ['C:\\Users\\A\\Scan.PNG'] });
    harness.register('perform-ocr');
    harness.register('save-searchable-pdf');
    await harness.call('select-images');
    for (const imagePath of ['c:/users/a/scan.png', 'C:\\USERS\\A\\SCAN.PNG', 'C:\\Users\\A\\sub\\..\\Scan.PNG']) {
      assert.equal((await harness.call('perform-ocr', { imagePath })).success, true, imagePath);
    }
    for (const imagePath of ['D:\\Users\\A\\Scan.PNG', '\\Users\\A\\Scan.PNG', 'Scan.PNG']) {
      assert.equal((await harness.call('perform-ocr', { imagePath })).success, false, imagePath);
    }
    assert.equal((await harness.call('save-searchable-pdf', { sourcePdfPath: 'c:/users/a/scan.png' })).success, true);
  });

  it('requires a chosen source for searchable PDFs', async () => {
    const harness = createHarness();
    const calls = harness.register('save-searchable-pdf');
    assert.deepEqual(await harness.call('save-searchable-pdf', { sourcePdfPath: '/etc/passwd' }), {
      success: false,
      error: FILE_NOT_CHOSEN_ERROR
    });
    assert.equal(calls.length, 0);
  });

  it('checks the simple argument shapes', async () => {
    const harness = createHarness();
    harness.register('remove-from-queue');
    harness.register('save-document-zip');
    harness.register('update-retention-policy');
    harness.register('open-external');
    for (const itemId of ['item-1', 7]) {
      assert.equal((await harness.call('remove-from-queue', itemId)).success, true, String(itemId));
    }
    for (const itemId of ['', 'x'.repeat(201), 1.5, null, {}, ['a']]) {
      assert.equal((await harness.call('remove-from-queue', itemId)).success, false, JSON.stringify(itemId));
    }
    assert.equal((await harness.call('save-document-zip', { markdownText: '# x' })).success, true);
    assert.equal((await harness.call('save-document-zip', {})).success, true);
    assert.equal((await harness.call('save-document-zip', { markdownText: 42 })).success, false);
    assert.equal((await harness.call('save-document-zip', '# x')).success, false);
    for (const policy of [undefined, null, { maxAgeDays: 30 }]) {
      assert.equal((await harness.call('update-retention-policy', policy)).success, true);
    }
    for (const policy of ['30', 30, [1]]) {
      assert.equal((await harness.call('update-retention-policy', policy)).success, false);
    }
    assert.equal((await harness.call('open-external', 'https://example.com/')).success, true);
    assert.equal((await harness.call('open-external', { href: 'https://example.com/' })).success, false);
  });

  it('accepts cleanup requests of limits and run ids only', async () => {
    const harness = createHarness();
    for (const channel of ['preview-retention-cleanup', 'apply-retention-cleanup']) {
      const calls = harness.register(channel);
      for (const request of [undefined, null, {}, { outputRetentionDays: 30 }, { runIds: ['queue_20261208_101500_123'] }]) {
        assert.equal((await harness.call(channel, request)).success, true, `${channel} ${JSON.stringify(request)}`);
      }
      for (const request of ['queue_1', ['queue_1'], { runIds: 'queue_1' }, { runIds: [7] }, { runIds: [''] },
        { runIds: ['x'.repeat(256)] }, { runIds: Array(10001).fill('queue_1') }]) {
        assert.equal((await harness.call(channel, request)).success, false, `${channel} ${JSON.stringify(request).slice(0, 60)}`);
      }
      assert.equal(calls.length, 5, `${channel} handler ran only for accepted requests`);
    }
  });

  it('opens a recorded run folder by target, never a path', async () => {
    const harness = createHarness();
    const calls = harness.register('open-folder');
    assert.equal((await harness.call('open-folder', { target: 'queue' })).success, true);
    assert.equal((await harness.call('open-folder', { target: 'single' })).success, true);
    for (const payload of [undefined, '/', 'queue', 'C:\\Windows\\System32\\calc.exe', { target: '/' },
      { target: 'outputs' }, { target: ['queue'] }, { path: '/', target: 'nothing' }, []]) {
      assert.deepEqual(await harness.call('open-folder', payload), { success: false, error: 'Unknown folder.' },
        JSON.stringify(payload));
    }
    assert.deepEqual(calls, [['queue'], ['single']]);
  });

  it('takes a queue item by its id for the per-item actions', async () => {
    const harness = createHarness();
    for (const channel of ['retry-queue-item', 'open-queue-item-folder', 'show-queue-item-result', 'copy-queue-item-result']) {
      const calls = harness.register(channel);
      for (const itemId of [0, 7, Number.MAX_SAFE_INTEGER]) {
        assert.equal((await harness.call(channel, itemId)).success, true, `${channel} ${itemId}`);
      }
      for (const itemId of [undefined, null, -1, 1.5, NaN, Infinity, 2 ** 60, '7', '/tmp', { id: 7 }, [7]]) {
        assert.deepEqual(await harness.call(channel, itemId), { success: false, error: 'Invalid queue item.' },
          `${channel} ${String(itemId)}`);
      }
      assert.deepEqual(calls, [[0], [7], [Number.MAX_SAFE_INTEGER]], channel);
    }
  });

  it('records the queue folder only when it lies inside the outputs folder', async () => {
    let queueFolder = `${OUTPUTS_DIR}/queue_1`;
    const harness = createHarness();
    harness.register('process-queue', () => ({ success: true, data: { queue_folder: queueFolder } }));
    assert.equal(harness.guard.getRecordedQueueFolder(), null);
    await harness.call('process-queue');
    assert.equal(harness.guard.getRecordedQueueFolder(), `${OUTPUTS_DIR}/queue_1`);

    for (queueFolder of ['/', OUTPUTS_DIR, `${OUTPUTS_DIR}/../secrets`, '/data/ocr/outputs-old/queue_2', 'queue_3', 42, null]) {
      await harness.call('process-queue');
      assert.equal(harness.guard.getRecordedQueueFolder(), `${OUTPUTS_DIR}/queue_1`, String(queueFolder));
    }
    queueFolder = `${OUTPUTS_DIR}/queue_4/../queue_5`;
    await harness.call('process-queue');
    assert.equal(harness.guard.getRecordedQueueFolder(), `${OUTPUTS_DIR}/queue_5`);
  });

  it('records each single run\'s folder, and forgets it when a success names none inside outputs', async () => {
    let outputDir = `${OUTPUTS_DIR}/single_1`;
    let succeeds = true;
    const harness = createHarness();
    harness.register('perform-ocr', () => (succeeds
      ? { success: true, data: { output_dir: outputDir } }
      : { success: false, error: 'ocr_failed' }));
    harness.register('select-image', { success: true, filePath: '/Users/a/one.png' });
    await harness.call('select-image');
    const ocr = () => harness.call('perform-ocr', { imagePath: '/Users/a/one.png' });

    assert.equal(harness.guard.getRecordedSingleRunFolder(), null);
    await ocr();
    assert.equal(harness.guard.getRecordedSingleRunFolder(), `${OUTPUTS_DIR}/single_1`);
    outputDir = `${OUTPUTS_DIR}/single_2`;
    await ocr();
    assert.equal(harness.guard.getRecordedSingleRunFolder(), `${OUTPUTS_DIR}/single_2`);
    for (outputDir of ['/', OUTPUTS_DIR, `${OUTPUTS_DIR}/../secrets`, 'single_3', undefined]) {
      await ocr();
      assert.equal(harness.guard.getRecordedSingleRunFolder(), null, String(outputDir));
    }
    // A failed OCR changes nothing; neither does a file that was never chosen.
    outputDir = `${OUTPUTS_DIR}/single_4`;
    await ocr();
    succeeds = false;
    outputDir = `${OUTPUTS_DIR}/single_5`;
    await ocr();
    await harness.call('perform-ocr', { imagePath: '/Users/a/other.png' });
    assert.equal(harness.guard.getRecordedSingleRunFolder(), `${OUTPUTS_DIR}/single_4`);
    assert.equal(harness.guard.getRecordedQueueFolder(), null);
  });

  it('lets the window display the running page image but never read it', async () => {
    let imagePath = '/var/folders/x/T/ocr_page_1.png';
    const harness = createHarness();
    harness.register('get-queue-status', () => ({ success: true, data: { current_file: { image_path: imagePath } } }));
    harness.register('perform-ocr');
    await harness.call('get-queue-status');
    assert.equal(harness.guard.approvedPaths.isViewable('/var/folders/x/T/ocr_page_1.png'), true);
    assert.equal(harness.guard.approvedPaths.isApprovedFile('/var/folders/x/T/ocr_page_1.png'), false);
    assert.equal((await harness.call('perform-ocr', { imagePath: '/var/folders/x/T/ocr_page_1.png' })).success, false);

    // Only the most recent previews stay viewable.
    for (let index = 2; index <= 300; index += 1) {
      imagePath = `/var/folders/x/T/ocr_page_${index}.png`;
      await harness.call('get-queue-status');
    }
    assert.equal(harness.guard.approvedPaths.isViewable('/var/folders/x/T/ocr_page_1.png'), false);
    assert.equal(harness.guard.approvedPaths.isViewable('/var/folders/x/T/ocr_page_44.png'), false);
    assert.equal(harness.guard.approvedPaths.isViewable('/var/folders/x/T/ocr_page_45.png'), true);
    assert.equal(harness.guard.approvedPaths.isViewable('/var/folders/x/T/ocr_page_300.png'), true);
  });

  it('approves a dropped file only when it is an existing image or PDF', async () => {
    const files = {
      '/Users/a/drop.png': 'file',
      '/Users/a/Drop.PDF': 'file',
      '/Users/a/folder.png': 'directory',
      '/Users/a/notes.txt': 'file'
    };
    const harness = createHarness({ files });
    harness.register('approve-dropped-file', (filePath) => ({ success: true, filePath }));
    harness.register('perform-ocr');

    assert.deepEqual(await harness.call('approve-dropped-file', '/Users/a/drop.png'), { success: true, filePath: '/Users/a/drop.png' });
    assert.equal((await harness.call('approve-dropped-file', '/Users/a/Drop.PDF')).success, true);
    for (const filePath of ['/Users/a/folder.png', '/Users/a/notes.txt', '/Users/a/missing.png', 'drop.png', '', 42, null]) {
      assert.equal((await harness.call('approve-dropped-file', filePath)).success, false, String(filePath));
    }
    assert.equal((await harness.call('perform-ocr', { imagePath: '/Users/a/drop.png' })).success, true);
    assert.equal((await harness.call('perform-ocr', { imagePath: '/Users/a/Drop.PDF' })).success, true);
    assert.equal((await harness.call('perform-ocr', { imagePath: '/Users/a/folder.png' })).success, false);
    assert.equal((await harness.call('perform-ocr', { imagePath: '/Users/a/notes.txt' })).success, false);
  });

  it('logs and ignores a failing bookkeeping step', async () => {
    const harness = createHarness();
    const brokenResult = {
      success: true,
      get filePaths() {
        throw new Error('boom');
      }
    };
    harness.register('select-images', brokenResult);
    assert.equal(await harness.call('select-images'), brokenResult);
    assert.equal(harness.logs.length, 1);
    assert.match(harness.logs[0].message, /"select-images" bookkeeping failed: boom/);
    // A failing handler still fails the call.
    harness.register('select-image', () => {
      throw new Error('dialog failed');
    });
    await assert.rejects(harness.call('select-image'), /dialog failed/);
  });

  it('forgets approved paths on reset, but keeps the recorded queue folder', async () => {
    const harness = createHarness();
    harness.register('select-image', { success: true, filePath: '/Users/a/one.png' });
    harness.register('process-queue', { success: true, data: { queue_folder: `${OUTPUTS_DIR}/queue_1` } });
    harness.register('perform-ocr');
    await harness.call('select-image');
    await harness.call('process-queue');
    harness.guard.reset();
    assert.equal((await harness.call('perform-ocr', { imagePath: '/Users/a/one.png' })).success, false);
    assert.equal(harness.guard.getRecordedQueueFolder(), `${OUTPUTS_DIR}/queue_1`);
  });
});

describe('createApprovedPaths', () => {
  it('keeps files, folders and previews apart', () => {
    const approved = createApprovedPaths({ platform: 'darwin' });
    assert.equal(approved.approveFile('/a/file.png'), true);
    assert.equal(approved.approveFolder('/a/folder'), true);
    assert.equal(approved.approvePreview('/tmp/page.png'), true);
    assert.equal(approved.approveFile('relative.png'), false);
    assert.equal(approved.approvePreview(''), false);

    assert.equal(approved.isApprovedFile('/a/file.png'), true);
    assert.equal(approved.isApprovedFile('/a/folder'), false);
    assert.equal(approved.isApprovedFolder('/a/file.png'), false);
    assert.equal(approved.isApprovedFile('/tmp/page.png'), false);
    assert.equal(approved.isViewable('/a/file.png'), true);
    assert.equal(approved.isViewable('/tmp/page.png'), true);
    assert.equal(approved.isViewable('/a/folder'), false);
    assert.equal(approved.isViewable(undefined), false);

    approved.clear();
    assert.equal(approved.isViewable('/a/file.png'), false);
    assert.equal(approved.isApprovedFolder('/a/folder'), false);
  });
});
