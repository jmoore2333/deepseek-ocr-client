// The engine contract as the renderer sees it through IPC (docs/backend-api.md):
// error codes, truncation fields, result files, the one-job gate, batched
// queue uploads, Retry Failed, model load errors and cancel, and searchable PDF
// export. Every launch uses the mock backend in a temporary profile.
const fs = require('fs');
const path = require('path');
const { test, expect } = require('@playwright/test');
const {
  PNG_1X1,
  chooseFilesInApp,
  createFixtures,
  createIsolatedProfile,
  launchApp,
  removeDirQuietly,
  removeIsolatedProfile
} = require('./helpers');

function copyFixture(source, folder, name) {
  const target = path.join(folder, name);
  fs.copyFileSync(source, target);
  return target;
}

// The app only accepts paths the user chose (lib/ipc-guard.js), so every path a
// payload hands to main is "chosen" through the file dialog first.
let currentApp = null;

function chosenPaths(method, payload) {
  if (!payload) return [];
  if (method === 'performOCR' && payload.imagePath) return [payload.imagePath];
  if (method === 'addToQueue' && Array.isArray(payload.filePaths)) return payload.filePaths;
  if (method === 'saveSearchablePdf' && payload.sourcePdfPath) return [payload.sourcePdfPath];
  return [];
}

async function api(window, method, payload) {
  const paths = chosenPaths(method, payload);
  if (paths.length && currentApp) {
    await chooseFilesInApp(currentApp, window, paths);
  }
  return window.evaluate(
    async ({ name, argument }) => window.appAPI[name](argument),
    { name: method, argument: payload }
  );
}

test.describe('OCR engine contract', () => {
  let electronApp;
  let window;
  let profile;
  let fixtures;

  async function start(env = {}) {
    ({ electronApp, window } = await launchApp({
      userDataDir: profile.userDataDir,
      dataDir: profile.dataDir,
      env
    }));
    currentApp = electronApp;
  }

  test.beforeEach(() => {
    profile = createIsolatedProfile();
    fixtures = createFixtures();
  });

  test.afterEach(async () => {
    if (electronApp) {
      await electronApp.close().catch(() => {});
      electronApp = null;
      currentApp = null;
      window = null;
    }
    removeIsolatedProfile(profile);
    removeDirQuietly(fixtures.dir);
  });

  test('single OCR reports truncation, applied sizes, files on disk and error codes', async () => {
    await start();
    const image = await api(window, 'performOCR', {
      imagePath: fixtures.imagePath, promptType: 'document', baseSize: 1024, imageSize: 640, cropMode: true
    });
    expect(image.success).toBe(true);
    expect(image.data.truncated).toBe(false);
    expect(image.data.applied_settings).toMatchObject({ base_size: 1024, image_size: 768, crop_mode: true });
    expect(image.data.requested_settings).toEqual({ base_size: 1024, image_size: 640, crop_mode: true });
    expect(image.data.warnings.join(' ')).toContain('image_size 640 -> 768');
    expect(fs.readFileSync(path.join(profile.dataDir, 'outputs', 'result.mmd'), 'utf-8')).toBe(image.data.result);

    const truncatedPdf = copyFixture(fixtures.pdfPath, fixtures.dir, 'mock-truncated.pdf');
    const pdf = await api(window, 'performOCR', { imagePath: truncatedPdf, promptType: 'ocr', cropMode: false });
    expect(pdf.success).toBe(true);
    expect(pdf.data.page_truncated).toEqual([false, false, true]);
    expect(pdf.data.truncated).toBe(true);
    expect(pdf.data.warnings.join(' ')).toContain('token limit');
    expect(fs.existsSync(path.join(profile.dataDir, 'outputs', 'result.mmd'))).toBe(false);
    expect(fs.readFileSync(path.join(profile.dataDir, 'outputs', 'result.txt'), 'utf-8')).toBe(pdf.data.result);

    const failing = copyFixture(fixtures.imagePath, fixtures.dir, 'mock-fail.png');
    const failed = await api(window, 'performOCR', { imagePath: failing, promptType: 'document' });
    expect(failed).toMatchObject({ success: false, error_code: 'ocr_failed', http_status: 500 });
    expect(failed.error).toContain('Simulated inference failure');

    const missing = await api(window, 'performOCR', { imagePath: path.join(fixtures.dir, 'gone.png') });
    expect(missing).toMatchObject({ success: false, error_code: 'file_missing' });

    const notes = path.join(fixtures.dir, 'notes.txt');
    fs.writeFileSync(notes, 'plain text');
    const unsupported = await api(window, 'performOCR', { imagePath: notes });
    expect(unsupported).toMatchObject({ success: false, error_code: 'unsupported_file', http_status: 400 });
  });

  test('a PDF read as plain text shows every page separator in the results panel', async () => {
    await start();
    const pdf = await api(window, 'performOCR', { imagePath: fixtures.pdfPath, promptType: 'ocr' });
    expect(pdf.success).toBe(true);
    // The renderer draws raw_tokens over the one page it previews, so PDFs send per-page tokens only.
    expect(pdf.data.raw_tokens).toBeNull();
    expect(pdf.data.page_raw_tokens).toHaveLength(3);
    expect(pdf.data.result).toMatch(/^--- Page 1 ---\n[\s\S]*\n\n--- Page 2 ---\n[\s\S]*\n\n--- Page 3 ---\n/);
    const rawFile = fs.readFileSync(path.join(profile.dataDir, 'outputs', 'raw_tokens.txt'), 'utf-8');
    expect(rawFile).toContain('--- Page 3 ---');

    await chooseFilesInApp(electronApp, window, [fixtures.pdfPath]);
    await window.evaluate((pdfPath) => window.loadImage(pdfPath), fixtures.pdfPath);
    await window.evaluate(() => {
      const select = document.getElementById('prompt-type');
      select.value = 'ocr';
      select.dispatchEvent(new Event('change', { bubbles: true }));
    });
    await window.locator('#ocr-btn').click();
    const results = window.locator('#results-content');
    for (const page of [1, 2, 3]) {
      await expect(results).toContainText(`--- Page ${page} ---`);
    }
    expect(await results.textContent()).toBe(pdf.data.result);
  });

  test('queue batches large selections, writes results, refuses a second job and retries failures', async () => {
    await start();
    const many = Array.from({ length: 120 }, (_, index) =>
      copyFixture(fixtures.imagePath, fixtures.dir, `page-${String(index).padStart(3, '0')}.png`));
    const notes = path.join(fixtures.dir, 'notes.txt');
    fs.writeFileSync(notes, 'plain text');
    const added = await api(window, 'addToQueue', {
      filePaths: [...many, notes, path.join(fixtures.dir, 'gone.png')], promptType: 'document'
    });
    expect(added.success).toBe(true);
    expect(added.data.added).toBe(120);
    expect(added.data.files).toHaveLength(120);
    expect(added.data.queue_length).toBe(120);
    expect(added.data.skipped.map((entry) => [entry.filename, entry.error_code]).sort()).toEqual([
      ['gone.png', 'file_missing'],
      ['notes.txt', 'unsupported_file']
    ]);
    expect((await api(window, 'clearQueue')).success).toBe(true);

    const onlyBad = await api(window, 'addToQueue', { filePaths: [notes] });
    expect(onlyBad).toMatchObject({ success: false, error_code: 'unsupported_file' });

    const failing = copyFixture(fixtures.imagePath, fixtures.dir, 'mock-fail.png');
    expect((await api(window, 'addToQueue', {
      filePaths: [fixtures.imagePath, failing, fixtures.pdfPath], promptType: 'document', cropMode: true
    })).data.added).toBe(3);

    const run = api(window, 'processQueue');
    await expect
      .poll(async () => (await api(window, 'getQueueStatus')).data.is_processing)
      .toBe(true);
    const busy = await api(window, 'performOCR', { imagePath: fixtures.imagePath });
    expect(busy).toMatchObject({ success: false, error_code: 'busy', http_status: 409 });
    expect(busy.data.running_job).toBe('queue');

    const result = await run;
    expect(result.success).toBe(true);
    expect(result.data).toMatchObject({ completed: 2, failed: 1, total: 3, canceled: false, truncated: 0 });
    const completed = result.data.results.filter((entry) => entry.status === 'completed');
    for (const entry of completed) {
      expect(fs.readdirSync(entry.output_dir).sort()).toEqual(['metadata.json', 'raw_tokens.txt', 'result.mmd']);
    }
    const pdfEntry = result.data.results.find((entry) => entry.filename === 'sample.pdf');
    expect(pdfEntry.page_truncated).toEqual([false, false, false]);
    expect(fs.existsSync(path.join(result.data.queue_folder, 'queue_summary.json'))).toBe(true);

    const status = await api(window, 'getQueueStatus');
    const failedItem = status.data.items.find((item) => item.status === 'failed');
    expect(failedItem.filename).toBe('mock-fail.png');
    expect(status.data.items.find((item) => item.filename === 'sample.png')).toMatchObject({
      truncated: false, warnings: [], input_type: 'image'
    });

    const retry = await api(window, 'retryFailedQueue');
    expect(retry).toMatchObject({ success: true, data: { retried: 1, missing: 0 } });
    const cancel = await api(window, 'cancelQueue');
    expect(cancel).toMatchObject({ success: false, error_code: 'not_processing', http_status: 409 });
  });

  test('model download progress can be cancelled', async () => {
    await start({ MOCK_SLOW_DOWNLOAD: '1' });
    expect((await api(window, 'loadModel')).success).toBe(true);
    await expect
      .poll(async () => {
        const progress = await api(window, 'getProgress');
        return progress.stage === 'downloading' && progress.download_bytes > 0 && progress.download_total_bytes > 0
          && progress.download_files_total > 0;
      })
      .toBe(true);
    const cancel = await api(window, 'cancelModelLoad');
    expect(cancel).toMatchObject({ success: true, data: { status: 'cancelling' } });
    await expect
      .poll(async () => {
        const progress = await api(window, 'getProgress');
        return `${progress.status}:${progress.error_code}`;
      })
      .toBe('error:cancelled');
    const again = await api(window, 'cancelModelLoad');
    expect(again).toMatchObject({ success: false, error_code: 'not_loading' });
  });

  test('unsupported hardware and a missing Tesseract are reported before any work starts', async () => {
    await start({ MOCK_LOAD_ERROR_CODE: 'unsupported_hardware', MOCK_TESSERACT_MISSING: '1' });
    const load = await api(window, 'loadModel');
    expect(load).toMatchObject({ success: false, error_code: 'unsupported_hardware', http_status: 422 });
    expect(load.error).toContain('not supported');

    const capabilities = await api(window, 'getSearchablePdfCapabilities');
    expect(capabilities).toMatchObject({ success: true, data: { tesseract_available: false, languages: [] } });

    // No save dialog may open: the export is refused first.
    await electronApp.evaluate(({ dialog }) => {
      dialog.showSaveDialog = async () => {
        throw new Error('The save dialog must not open');
      };
    });
    const exported = await api(window, 'saveSearchablePdf', { sourcePdfPath: fixtures.pdfPath });
    expect(exported).toMatchObject({ success: false, error_code: 'tesseract_missing' });
  });

  test('searchable PDF export passes the language and checks it first', async () => {
    await start({ DEEPSEEK_OCR_TESSERACT_LANG: 'deu' });
    const capabilities = await api(window, 'getSearchablePdfCapabilities');
    expect(capabilities.data).toMatchObject({ tesseract_available: true, default_language: 'deu' });

    const target = path.join(fixtures.dir, 'exported.pdf');
    await electronApp.evaluate(({ dialog }, filePath) => {
      dialog.showSaveDialog = async () => ({ canceled: false, filePath });
    }, target);
    const missingLanguage = await api(window, 'saveSearchablePdf', { sourcePdfPath: fixtures.pdfPath, language: 'fra' });
    expect(missingLanguage).toMatchObject({ success: false, error_code: 'language_missing' });
    expect(fs.existsSync(target)).toBe(false);

    const exported = await api(window, 'saveSearchablePdf', { sourcePdfPath: fixtures.pdfPath });
    expect(exported).toMatchObject({ success: true, filePath: target, language: 'deu', pagesWithNewText: 1 });
    expect(fs.readFileSync(target)).toEqual(fs.readFileSync(fixtures.pdfPath));

    const notPdf = path.join(fixtures.dir, 'fake.pdf');
    fs.writeFileSync(notPdf, PNG_1X1);
    const refused = await api(window, 'saveSearchablePdf', { sourcePdfPath: notPdf, language: 'eng' });
    expect(refused).toMatchObject({ success: false, error_code: 'pdf_invalid', http_status: 400 });
  });
});
