// Queue controls from the UI: Pause, Resume, Cancel and Retry Failed, removing
// items while a run is going, and the startup error panel. The mock backend's
// MOCK_INFERENCE_HOLD_FILE holds each model call while its file exists, so a
// test can act while an item is being read. Every launch uses a throwaway
// profile (helpers.launchApp); window.confirm and the clipboard are stubbed in
// the page, and the file dialog in main.
const fs = require('fs');
const path = require('path');
const { test, expect } = require('@playwright/test');
const {
  PNG_1X1,
  createIsolatedProfile,
  launchApp,
  readDiscoveryFile,
  removeDirQuietly,
  removeIsolatedProfile,
  waitForStartupState,
  writeFileEnsuringDir
} = require('./helpers');

async function stubOpenDialog(electronApp, filePaths) {
  await electronApp.evaluate(({ dialog }, paths) => {
    dialog.showOpenDialog = async () => ({ canceled: false, filePaths: paths });
  }, filePaths);
}

// window.confirm answers `answer` and records each question.
async function stubConfirm(window, answer) {
  await window.evaluate((value) => {
    window.__confirmQuestions = [];
    window.confirm = (question) => {
      window.__confirmQuestions.push(String(question));
      return value;
    };
  }, answer);
}

function queueItem(window, fileName) {
  return window.locator('.queue-item').filter({ has: window.locator('.queue-item-filename', { hasText: fileName }) });
}

function queueStatus(window) {
  return window.evaluate(async () => (await window.appAPI.getQueueStatus()).data);
}

test.describe('Queue controls', () => {
  let electronApp;
  let window;
  let profile;
  let inputs;
  let holdFile;

  test.beforeEach(() => {
    profile = createIsolatedProfile();
    inputs = path.join(profile.root, 'inputs');
    holdFile = path.join(profile.root, 'hold-inference');
  });

  test.afterEach(async () => {
    if (holdFile) {
      fs.rmSync(holdFile, { force: true });
    }
    if (electronApp) {
      await electronApp.close().catch(() => {});
      electronApp = null;
    }
    if (profile) {
      removeIsolatedProfile(profile);
      profile = null;
    }
  });

  function inputFiles(...names) {
    return names.map((name) => {
      const filePath = path.join(inputs, name);
      writeFileEnsuringDir(filePath, PNG_1X1);
      return filePath;
    });
  }

  async function start(env = {}) {
    ({ electronApp, window } = await launchApp({ ...profile, env: { MOCK_INFERENCE_HOLD_FILE: holdFile, ...env } }));
  }

  async function addFiles(filePaths) {
    await stubOpenDialog(electronApp, filePaths);
    await window.locator('#add-files-btn').click();
    await expect(window.locator('.queue-item')).toHaveCount(filePaths.length);
  }

  function hold() {
    fs.writeFileSync(holdFile, 'held\n');
  }

  function release() {
    fs.rmSync(holdFile, { force: true });
  }

  test('a finished row keeps its buttons while another item runs, so a click is not lost to a status poll', async () => {
    await start();
    await addFiles(inputFiles('first.png'));
    await window.locator('#process-queue-btn').click();
    const first = queueItem(window, 'first.png');
    await expect(first).toHaveClass(/completed/);
    await stubOpenDialog(electronApp, inputFiles('second.png'));
    await window.locator('#add-files-btn').click();
    await expect(window.locator('.queue-item')).toHaveCount(2);

    hold();
    await window.locator('#process-queue-btn').click();
    await expect(queueItem(window, 'second.png')).toHaveClass(/processing/);
    // Mark the finished row's Copy button, then let several 500 ms status polls pass:
    // the button must still be the same element, not a rebuilt copy.
    await first.locator('.queue-item-copy').evaluate((button) => { button.dataset.probe = 'kept'; });
    await window.waitForTimeout(1600);
    await expect(first.locator('.queue-item-copy')).toHaveAttribute('data-probe', 'kept');

    release();
    await expect(queueItem(window, 'second.png')).toHaveClass(/completed/);
  });

  test('Pause, Resume and Cancel', async () => {
    await start();
    await addFiles(inputFiles('first.png', 'second.png', 'third.png'));
    await expect(queueItem(window, 'first.png').locator('.queue-item-remove')).toBeVisible();

    hold();
    await window.locator('#process-queue-btn').click();
    const first = queueItem(window, 'first.png');
    await expect(first).toHaveClass(/processing/);
    // An image is page 1 of 1, shown once: "(Page 1/1)", never "((page 1/1))".
    await expect(first.locator('.status-badge')).toHaveText(/^Processing\.\.\. \d+% \(Page 1\/1\)$/);
    // Nothing can be removed while the queue runs.
    await expect(window.locator('.queue-item-remove')).toHaveCount(0);
    await expect(window.locator('#resume-queue-btn')).toBeHidden();

    // Pause: the item being read finishes, the next one waits.
    await window.locator('#pause-queue-btn').click();
    await expect(window.locator('#resume-queue-btn')).toBeVisible();
    await expect(window.locator('#pause-queue-btn')).toBeHidden();
    await expect(window.locator('#queue-progress-text')).toContainText('(paused)');
    release();
    await expect(first).toHaveClass(/completed/);
    await expect.poll(async () => (await window.evaluate(() => window.appAPI.getProgress())).message)
      .toBe('Queue paused - waiting to resume...');
    await expect(queueItem(window, 'second.png')).toHaveClass(/pending/);
    await expect(window.locator('#queue-progress-text')).toHaveText('1/3 (paused)');
    expect(await queueStatus(window)).toMatchObject({ paused: true, is_processing: true, completed: 1, pending: 2 });

    // Resume: the second item starts.
    hold();
    await window.locator('#resume-queue-btn').click();
    await expect(window.locator('#resume-queue-btn')).toBeHidden();
    await expect(window.locator('#pause-queue-btn')).toBeVisible();
    await expect(queueItem(window, 'second.png')).toHaveClass(/processing/);

    // Cancel asks first; "no" changes nothing.
    await stubConfirm(window, false);
    await window.locator('#cancel-queue-btn').click();
    expect(await window.evaluate(() => window.__confirmQuestions)).toEqual(['Cancel queue processing after the current step?']);
    expect((await queueStatus(window)).cancel_requested).toBe(false);

    // "Yes": the item being read finishes, the rest stays in the queue.
    await stubConfirm(window, true);
    await window.locator('#cancel-queue-btn').click();
    await expect.poll(async () => (await queueStatus(window)).cancel_requested).toBe(true);
    release();
    await expect(window.locator('.queue-summary-title')).toHaveText('Queue stopped');
    await expect(window.locator('.queue-summary-rows')).toContainText('items not yet processed stay in the queue');
    await expect(queueItem(window, 'second.png')).toHaveClass(/completed/);
    await expect(queueItem(window, 'third.png')).toHaveClass(/pending/);
    await expect(queueItem(window, 'third.png').locator('.queue-item-remove')).toBeVisible();
    await expect(window.locator('#cancel-queue-btn')).toBeDisabled();
    await expect(window.locator('#pause-queue-btn')).toBeDisabled();
    expect(await queueStatus(window)).toMatchObject({ paused: false, cancel_requested: false, is_processing: false });

    // The next run picks up where the canceled one stopped.
    await window.locator('#process-queue-btn').click();
    await expect(window.locator('.queue-summary-title')).toHaveText('Queue complete');
    await expect(queueItem(window, 'third.png')).toHaveClass(/completed/);
  });

  test('Retry Failed runs failed items again, and names the ones that cannot run', async () => {
    await start();
    await addFiles(inputFiles('mock-fail-once.png', 'ok.png', 'mock-fail.png'));
    await expect(window.locator('#retry-failed-btn')).toBeDisabled();

    await window.locator('#process-queue-btn').click();
    await expect(window.locator('.queue-summary-title')).toHaveText('Queue finished with errors');
    await expect(queueItem(window, 'mock-fail-once.png')).toHaveClass(/failed/);
    await expect(queueItem(window, 'mock-fail-once.png').locator('.status-badge')).toContainText('Failed:');
    await expect(queueItem(window, 'ok.png')).toHaveClass(/completed/);
    await expect(window.locator('#retry-failed-btn')).toBeEnabled();

    // The always-failing item's uploaded copy is gone (as after a cleanup): it stays failed and says why.
    const failing = (await queueStatus(window)).items.find((item) => item.filename === 'mock-fail.png');
    const sessions = fs.readdirSync(path.join(profile.dataDir, 'tmp')).filter((name) => name.startsWith('session-'));
    expect(sessions).toHaveLength(1);
    const uploadDir = path.join(profile.dataDir, 'tmp', sessions[0], 'uploads', `item-${failing.id}`);
    expect(fs.existsSync(uploadDir)).toBe(true);
    removeDirQuietly(uploadDir);

    await window.locator('#retry-failed-btn').click();
    await expect(window.locator('.message-card.success'))
      .toContainText('Moved 1 failed item back to pending. Choose Process Queue to start.');
    // Nothing runs until Process Queue.
    await window.waitForTimeout(1000);
    await expect(queueItem(window, 'mock-fail-once.png')).toHaveClass(/pending/);
    await expect(queueItem(window, 'mock-fail-once.png')).toHaveClass(/pending/);
    await expect(queueItem(window, 'mock-fail.png')).toHaveClass(/failed/);
    await expect(queueItem(window, 'mock-fail.png').locator('.status-badge')).toHaveAttribute(
      'title', 'The uploaded copy of this file is no longer available. Remove it and add the file again.'
    );

    await window.locator('#process-queue-btn').click();
    await expect(window.locator('.queue-summary-title')).toHaveText('Queue complete');
    await expect(queueItem(window, 'mock-fail-once.png')).toHaveClass(/completed/);
    // The item that cannot run is still listed as failed, so Retry Failed stays available for it.
    await expect(queueItem(window, 'mock-fail.png')).toHaveClass(/failed/);
    await window.locator('#retry-failed-btn').click();
    await expect(window.locator('.message-card.success .message-text')).toHaveText('Moved 0 failed items back to pending.');
  });

  test('the item being read cannot be removed; a waiting one can', async () => {
    await start();
    await addFiles(inputFiles('first.png', 'second.png', 'third.png'));
    const ids = Object.fromEntries((await queueStatus(window)).items.map((item) => [item.filename, item.id]));

    hold();
    await window.locator('#process-queue-btn').click();
    await expect(queueItem(window, 'first.png')).toHaveClass(/processing/);

    // The renderer's own remove path, as its Remove button would call it.
    await window.evaluate((itemId) => window.removeFromQueue(itemId), ids['first.png']);
    await expect(window.locator('.message-card.error')).toContainText('The item could not be removed');
    await expect(window.locator('.message-card.error')).toContainText('Cannot remove item currently processing');
    await expect(queueItem(window, 'first.png')).toHaveClass(/processing/);

    await window.evaluate((itemId) => window.removeFromQueue(itemId), ids['second.png']);
    await expect(window.locator('.queue-item')).toHaveCount(2);
    await expect(queueItem(window, 'second.png')).toHaveCount(0);

    release();
    await expect(window.locator('.queue-summary-title')).toHaveText('Queue complete');
    await expect(window.locator('.queue-summary-rows dd').first()).toHaveText('2');
    await expect(queueItem(window, 'first.png')).toHaveClass(/completed/);
    await expect(queueItem(window, 'third.png')).toHaveClass(/completed/);
  });

  test('a queue another client adds and starts shows here, with its Cancel', async () => {
    await start();
    hold();
    await expect(window.locator('#queue-count')).toHaveText('0');
    // What the MCP server does: the discovery file's URL and token.
    const { url, token } = readDiscoveryFile(profile.userDataDir);
    const form = new FormData();
    form.append('files', new Blob([PNG_1X1], { type: 'image/png' }), 'from-mcp-1.png');
    form.append('files', new Blob([PNG_1X1], { type: 'image/png' }), 'from-mcp-2.png');
    const added = await fetch(`${url}/queue/add`, { method: 'POST', headers: { 'X-DeepSeek-Token': token }, body: form });
    expect(added.status).toBe(200);
    const run = fetch(`${url}/queue/process`, { method: 'POST', headers: { 'X-DeepSeek-Token': token } });
    await expect(window.locator('#queue-count')).toHaveText('2', { timeout: 12000 });
    await expect(window.locator('.queue-item.processing')).toHaveCount(1);
    await expect(window.locator('#cancel-queue-btn')).toBeEnabled();
    await stubConfirm(window, true);
    await window.locator('#cancel-queue-btn').click();
    release();
    const answer = await (await run).json();
    expect(answer.canceled).toBe(true);
  });

  test('a queue run that fails shows the error in place of the live preview', async () => {
    await start({ MOCK_LOAD_ERROR_CODE: 'download_failed' });
    await addFiles(inputFiles('first.png'));
    await window.locator('#process-queue-btn').click();
    await expect(window.locator('#results-content .result-error-title')).toHaveText('The queue could not run');
    await expect(window.locator('#results-content .placeholder-text')).toHaveCount(0);
    await expect(window.locator('#ocr-preview-image')).not.toHaveAttribute('src', /.+/);
  });

  test('when the engine stops during a run, the preview goes and Restart says the queue is empty', async () => {
    await start();
    await addFiles(inputFiles('first.png', 'second.png'));
    hold();
    await window.locator('#process-queue-btn').click();
    await expect(queueItem(window, 'first.png')).toHaveClass(/processing/);
    await expect(window.locator('#results-content .placeholder-text')).toContainText('Processing first.png');
    process.kill(readDiscoveryFile(profile.userDataDir).pid, 'SIGKILL');
    await expect(window.locator('#results-content .result-error-title')).toHaveText('The queue could not run', { timeout: 15000 });
    await expect(window.locator('#ocr-preview-image')).not.toHaveAttribute('src', /.+/);
    release();
    await window.locator('#restart-backend-btn').click();
    await expect(window.locator('#message-banner .message-card.warning'))
      .toContainText('The OCR engine restarted with an empty queue. Add the 2 unfinished files again.', { timeout: 30000 });
    await expect(window.locator('#queue-count')).toHaveText('0');
    await expect(window.locator('#results-content')).not.toContainText('Processing');
  });

  test('keyboard focus stays in the queue after Retry and Remove, and a double click removes once', async () => {
    await start();
    await addFiles(inputFiles('scan-mock-fail-once.png'));
    await window.locator('#process-queue-btn').click();
    await expect(queueItem(window, 'scan-mock-fail-once.png')).toHaveClass(/failed/);
    await stubOpenDialog(electronApp, inputFiles('second.png', 'third.png', 'fourth.png'));
    await window.locator('#add-files-btn').click();
    await expect(window.locator('.queue-item')).toHaveCount(4);
    const focusedRow = () => window.evaluate(() => {
      const element = document.activeElement;
      const row = element && element.closest('.queue-item');
      return row ? [row.querySelector('.queue-item-filename').textContent, element.dataset.action] : element && element.id;
    });

    // Retry: the row keeps only its other buttons.
    await queueItem(window, 'scan-mock-fail-once.png').locator('[data-action="retry"]').focus();
    await window.keyboard.press('Enter');
    await expect(queueItem(window, 'scan-mock-fail-once.png')).toHaveClass(/pending/);
    await expect.poll(focusedRow).toEqual(['scan-mock-fail-once.png', 'remove']);

    // Remove: the row in its place gets the focus.
    await queueItem(window, 'second.png').locator('[data-action="remove"]').focus();
    await window.keyboard.press('Enter');
    await expect(window.locator('.queue-item')).toHaveCount(3);
    await expect.poll(focusedRow).toEqual(['third.png', 'remove']);

    await queueItem(window, 'third.png').locator('[data-action="remove"]').dblclick();
    await expect(window.locator('.queue-item')).toHaveCount(2);
    await window.waitForTimeout(500);
    await expect(window.locator('#message-banner .message-card.error')).toHaveCount(0);
  });
});

test.describe('Startup error', () => {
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

  test('shows what failed, copies the details, and Restart recovers', async () => {
    const marker = path.join(profile.root, 'import-error-once');
    ({ electronApp, window } = await launchApp({
      ...profile,
      env: { MOCK_IMPORT_ERROR_ONCE_FILE: marker },
      waitForReady: false
    }));
    await waitForStartupState(window, 'error', 15000);

    await expect(window.locator('#startup-panel')).toHaveAttribute('data-state', 'error');
    await expect(window.locator('#startup-panel')).toBeVisible();
    await expect(window.locator('#startup-message')).toContainText('could not load its Python packages');
    // The backend's last output (its traceback) is in Details.
    await expect(window.locator('#startup-details')).toBeVisible();
    await window.locator('#startup-details summary').click();
    const details = window.locator('#startup-details-text');
    await expect(details).toContainText("ModuleNotFoundError: No module named 'flask'");
    await expect(details).toContainText('Traceback (most recent call last):');
    for (const id of ['#load-model-btn', '#add-files-btn', '#add-folder-btn', '#process-queue-btn']) {
      await expect(window.locator(id)).toBeDisabled();
    }
    await expect(window.locator('#restart-backend-btn')).toBeVisible();
    await expect(window.locator('#startup-diagnostics-btn')).toBeVisible();

    // Copy details: the text goes to the (stubbed) clipboard.
    await window.evaluate(() => {
      window.__copied = [];
      Object.defineProperty(navigator.clipboard, 'writeText', {
        configurable: true,
        value: async (text) => {
          window.__copied.push(text);
        }
      });
    });
    await window.locator('#copy-startup-details-btn').click();
    await expect(window.locator('#copy-startup-details-btn')).toHaveText('Copied!');
    expect(await window.evaluate(() => window.__copied)).toEqual([await details.textContent()]);

    await window.locator('#restart-backend-btn').click();
    await waitForStartupState(window, 'ready');
    await expect(window.locator('#startup-panel')).toHaveAttribute('data-state', 'ready');
    await expect(window.locator('#startup-details')).toBeHidden();
    await expect(window.locator('#load-model-btn')).toBeEnabled();
    await expect(window.locator('#add-files-btn')).toBeEnabled();
    await expect(window.locator('#restart-backend-btn')).toBeHidden();
  });
});
