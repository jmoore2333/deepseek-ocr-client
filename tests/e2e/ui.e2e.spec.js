// Renderer safety, state, accessibility and script handling (WS-3), plus the
// results-retention flows (D8). Every launch uses a throwaway profile and data
// root (helpers.launchApp), and the mock backend.
const fs = require('fs');
const os = require('os');
const path = require('path');
const zlib = require('zlib');
const { test, expect } = require('@playwright/test');
const {
  chooseFilesInApp,
  createFixtures,
  createIsolatedProfile,
  launchApp,
  readDiscoveryFile,
  removeDirQuietly,
  removeIsolatedProfile,
  waitForStartupState,
  writeFileEnsuringDir
} = require('./helpers');

const DAY_MS = 24 * 60 * 60 * 1000;

// ---------- fixtures ----------

const CRC_TABLE = Array.from({ length: 256 }, (_, n) => {
  let c = n;
  for (let k = 0; k < 8; k += 1) {
    c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  }
  return c >>> 0;
});

function crc32(buffer) {
  let crc = 0xffffffff;
  for (const byte of buffer) {
    crc = CRC_TABLE[(crc ^ byte) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const length = Buffer.alloc(4);
  length.writeUInt32BE(data.length);
  const body = Buffer.concat([Buffer.from(type, 'ascii'), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body));
  return Buffer.concat([length, body, crc]);
}

// A solid-color RGB PNG of the given size.
function makePng(width, height, rgb = [236, 232, 224]) {
  const rowLength = width * 3 + 1;
  const raw = Buffer.alloc(rowLength * height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      raw.set(rgb, y * rowLength + 1 + x * 3);
    }
  }
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header[8] = 8; // bit depth
  header[9] = 2; // RGB
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    pngChunk('IHDR', header),
    pngChunk('IDAT', zlib.deflateSync(raw)),
    pngChunk('IEND', Buffer.alloc(0))
  ]);
}

function writeJson(filePath, value) {
  writeFileEnsuringDir(filePath, JSON.stringify(value, null, 2));
}

function readRequestLog(filePath) {
  if (!fs.existsSync(filePath)) {
    return [];
  }
  return fs.readFileSync(filePath, 'utf-8').split('\n').filter(Boolean).map((line) => JSON.parse(line));
}

// A queue_* run folder with one file, last changed ageDays ago.
function seedQueueRun(outputsDir, name, ageDays) {
  const runDir = path.join(outputsDir, name);
  writeFileEnsuringDir(path.join(runDir, 'result.md'), `# ${name}\n`);
  const when = new Date(Date.now() - ageDays * DAY_MS);
  fs.utimesSync(path.join(runDir, 'result.md'), when, when);
  fs.utimesSync(runDir, when, when);
  return runDir;
}

// ---------- page helpers ----------

async function stubOpenDialog(electronApp, filePaths) {
  await electronApp.evaluate(({ dialog }, paths) => {
    dialog.showOpenDialog = async () => ({ canceled: false, filePaths: paths });
  }, filePaths);
}

// The app only reads files the user chose (lib/ipc-guard.js): choose it first.
async function loadInput(electronApp, window, filePath) {
  await chooseFilesInApp(electronApp, window, [filePath]);
  await window.evaluate((inputPath) => window.loadImage(inputPath), filePath);
}

async function useAdvancedMode(window) {
  await window.locator('#ui-mode-advanced-btn').click();
  await expect(window.locator('body')).toHaveAttribute('data-ui-mode', 'advanced');
}

async function runOcrAndWait(window) {
  await window.locator('#ocr-btn').click();
  await expect(window.locator('#ocr-btn-text')).toHaveText('Run OCR', { timeout: 30000 });
  await expect(window.locator('#copy-btn')).toBeVisible();
}

function modelPair(window) {
  return window.evaluate(() => [
    document.getElementById('model-status').textContent,
    document.getElementById('load-model-btn').textContent
  ]);
}

test.describe('Renderer UI', () => {
  let electronApp;
  let window;
  let profile;
  let fixtures;
  let scratch;

  test.beforeEach(() => {
    profile = createIsolatedProfile();
    fixtures = createFixtures();
    scratch = fs.mkdtempSync(path.join(os.tmpdir(), 'deepseek-ocr-ui-'));
  });

  test.afterEach(async () => {
    if (electronApp) {
      await electronApp.close().catch(() => {});
      electronApp = null;
    }
    removeIsolatedProfile(profile);
    removeDirQuietly(fixtures.dir);
    removeDirQuietly(scratch);
  });

  test('file names and backend errors with markup render as inert text', async () => {
    test.skip(process.platform === 'win32', "'<' and '>' are not allowed in Windows file names");
    const markupName = '<img src=x onerror=window.__pwned=1>.png';
    const markupPath = path.join(scratch, markupName);
    fs.writeFileSync(markupPath, makePng(32, 24));
    const errorText = '<img src=x onerror=window.__pwned=2> <b>engine</b> failed';
    ({ electronApp, window } = await launchApp({ ...profile, env: { MOCK_OCR_ERROR_MESSAGE: errorText } }));

    await loadInput(electronApp, window, markupPath);
    await expect(window.locator('#selected-file-label')).toHaveText(markupName);

    await stubOpenDialog(electronApp, [markupPath]);
    await window.locator('#add-files-btn').click();
    await expect(window.locator('.queue-item-filename')).toHaveText([markupName]);

    await window.locator('#ocr-btn').click();
    await expect(window.locator('.message-card.error .message-text')).toHaveText(errorText);
    await expect(window.locator('#results-content .result-error')).toContainText(errorText);

    const report = await window.evaluate(() => ({
      injectedImages: document.querySelectorAll('.queue-list img, #selected-file-label img, #message-banner img, #results-content img').length,
      boldTags: document.querySelectorAll('#message-banner b, #results-content b').length,
      pwned: window.__pwned ?? null
    }));
    expect(report).toEqual({ injectedImages: 0, boldTags: 0, pwned: null });
  });

  test('controls stay disabled until the backend is ready and after it exits; Restart brings them back', async () => {
    ({ electronApp, window } = await launchApp({ ...profile, env: { MOCK_STARTUP_DELAY_MS: '5000' }, waitForReady: false }));
    await window.waitForLoadState('domcontentloaded');

    for (const id of ['#load-model-btn', '#add-files-btn', '#add-folder-btn', '#ocr-btn', '#process-queue-btn']) {
      await expect(window.locator(id)).toBeDisabled();
    }
    await expect(window.locator('#load-model-btn')).toHaveAttribute('title', /starting/i);
    await expect(window.locator('#server-status')).toContainText('Starting');
    await expect(window.locator('#model-status')).toHaveText('Unknown');

    await waitForStartupState(window, 'ready');
    await expect(window.locator('#load-model-btn')).toBeEnabled();
    await expect(window.locator('#add-files-btn')).toBeEnabled();
    await expect(window.locator('#server-status')).toHaveText('Connected');

    // The backend dies: everything that needs it is disabled again, and Restart is offered.
    const { pid } = readDiscoveryFile(profile.userDataDir);
    process.kill(pid, 'SIGKILL');
    await expect(window.locator('#server-status')).toHaveText('Stopped');
    for (const id of ['#load-model-btn', '#add-files-btn', '#add-folder-btn']) {
      await expect(window.locator(id)).toBeDisabled();
    }
    await expect(window.locator('#load-model-btn')).toHaveAttribute('title', /stopped/i);
    await expect(window.locator('#restart-backend-btn')).toBeVisible();

    await window.locator('#restart-backend-btn').click();
    await expect(window.locator('#server-status')).toHaveText('Connected', { timeout: 30000 });
    await expect(window.locator('#load-model-btn')).toBeEnabled();
    await expect(window.locator('#restart-backend-btn')).toBeHidden();
  });

  test('the Load Model label always matches the model badge', async () => {
    const holdFile = path.join(scratch, 'hold-model-load');
    fs.writeFileSync(holdFile, 'hold');
    ({ electronApp, window } = await launchApp({ ...profile, env: { MOCK_MODEL_LOAD_HOLD_FILE: holdFile } }));

    await expect.poll(() => modelPair(window)).toEqual(['Not loaded', 'Load Model']);
    await window.locator('#load-model-btn').click();
    await expect.poll(() => modelPair(window)).toEqual(['Loading…', 'Loading Model…']);
    await expect(window.locator('#load-model-btn')).toBeDisabled();

    const allowed = new Set([
      JSON.stringify(['Loading…', 'Loading Model…']),
      JSON.stringify(['Loaded', 'Model Loaded ✓'])
    ]);
    fs.rmSync(holdFile);
    const seen = [];
    for (let sample = 0; sample < 30; sample += 1) {
      const pair = await modelPair(window);
      seen.push(JSON.stringify(pair));
      if (pair[0] === 'Loaded') {
        break;
      }
      await new Promise((resolve) => setTimeout(resolve, 100));
    }
    expect(seen.filter((pair) => !allowed.has(pair))).toEqual([]);
    await expect.poll(() => modelPair(window)).toEqual(['Loaded', 'Model Loaded ✓']);
  });

  test('Run OCR during a stuck model load shows a waiting state, then runs', async () => {
    const holdFile = path.join(scratch, 'hold-model-load');
    fs.writeFileSync(holdFile, 'hold');
    ({ electronApp, window } = await launchApp({ ...profile, env: { MOCK_MODEL_LOAD_HOLD_FILE: holdFile } }));

    await loadInput(electronApp, window, fixtures.imagePath);
    await window.locator('#load-model-btn').click();
    await expect.poll(() => modelPair(window)).toEqual(['Loading…', 'Loading Model…']);

    // Clickable while the model loads, and visibly waiting once clicked.
    await expect(window.locator('#ocr-btn')).toBeEnabled();
    await window.locator('#ocr-btn').click();
    await expect(window.locator('#ocr-btn-text')).toHaveText('Waiting for model…');
    await expect(window.locator('#ocr-btn')).toBeDisabled();
    await expect(window.locator('#progress-status')).toContainText(/Loading model|Waiting for the model/);
    await expect(window.locator('#select-btn')).toBeDisabled();

    fs.rmSync(holdFile);
    await expect(window.locator('#results-content h1')).toHaveText('Mock OCR Output', { timeout: 30000 });
    await expect(window.locator('#ocr-btn-text')).toHaveText('Run OCR');
    await expect.poll(() => modelPair(window)).toEqual(['Loaded', 'Model Loaded ✓']);
  });

  test('the queue summary is readable and never prints "null"', async () => {
    ({ electronApp, window } = await launchApp(profile));
    await stubOpenDialog(electronApp, [fixtures.imagePath]);
    await window.locator('#add-files-btn').click();
    await expect(window.locator('.queue-item')).toHaveCount(1);
    await window.locator('#process-queue-btn').click();
    await expect(window.locator('.queue-summary')).toBeVisible({ timeout: 30000 });
    await expect(window.locator('.queue-summary-title')).toHaveText('Queue complete');
    await expect(window.locator('.queue-summary-path')).toContainText(path.join(profile.dataDir, 'outputs'));
    await expect(window.locator('#open-output-btn')).toBeVisible();
    // Single-result actions do not act on a queue run.
    await expect(window.locator('#copy-btn')).toBeHidden();

    const ratios = await window.evaluate(() => {
      const parse = (value) => {
        const match = value.match(/rgba?\(([^)]+)\)/);
        const parts = match ? match[1].split(',').map((part) => parseFloat(part)) : [0, 0, 0, 0];
        return { r: parts[0], g: parts[1], b: parts[2], a: parts.length > 3 ? parts[3] : 1 };
      };
      const channel = (value) => {
        const c = value / 255;
        return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
      };
      const luminance = ({ r, g, b }) => 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
      const backgroundOf = (element) => {
        for (let node = element; node; node = node.parentElement) {
          const color = parse(getComputedStyle(node).backgroundColor);
          if (color.a >= 1) {
            return color;
          }
        }
        return { r: 0, g: 0, b: 0, a: 1 };
      };
      const summary = document.querySelector('.queue-summary');
      return [summary, ...summary.querySelectorAll('*')]
        .filter((element) => [...element.childNodes].some((node) => node.nodeType === Node.TEXT_NODE && node.textContent.trim()))
        .map((element) => {
          const fg = luminance(parse(getComputedStyle(element).color));
          const bg = luminance(backgroundOf(element));
          return { text: element.textContent.trim().slice(0, 40), ratio: (Math.max(fg, bg) + 0.05) / (Math.min(fg, bg) + 0.05) };
        });
    });
    expect(ratios.length).toBeGreaterThan(5);
    for (const { text, ratio } of ratios) {
      expect(ratio, text).toBeGreaterThanOrEqual(4.5);
    }

    // Nothing pending: the backend answers queue_folder null.
    await window.evaluate(() => window.processQueue());
    await expect(window.locator('.queue-summary-title')).toHaveText('Nothing to process');
    await expect(window.locator('.queue-summary')).not.toContainText('null');
    await expect(window.locator('.queue-summary-path')).toHaveCount(0);
    await expect(window.locator('#open-output-btn')).toBeHidden();
  });

  test('live regions exist, the mode toggle reports its state, and Escape closes the lightbox', async () => {
    ({ electronApp, window } = await launchApp(profile));

    const regions = await window.evaluate(() => ['message-banner', 'progress-status', 'startup-message', 'queue-progress-text', 'retention-status']
      .map((id) => {
        const element = document.getElementById(id);
        return [id, element.getAttribute('aria-live'), element.getAttribute('role')];
      }));
    for (const [id, live, role] of regions) {
      expect(live, id).toBe('polite');
      expect(role, id).toBe('status');
    }
    await expect(window.locator('#ui-mode-basic-btn')).toHaveAttribute('aria-pressed', 'true');
    await useAdvancedMode(window);
    await expect(window.locator('#ui-mode-advanced-btn')).toHaveAttribute('aria-pressed', 'true');
    await expect(window.locator('#ui-mode-basic-btn')).toHaveAttribute('aria-pressed', 'false');

    const buttonFontSizes = await window.evaluate(() => [...document.querySelectorAll('button')]
      .filter((button) => button.offsetParent !== null)
      .map((button) => parseFloat(getComputedStyle(button).fontSize)));
    expect(Math.min(...buttonFontSizes)).toBeGreaterThanOrEqual(12);

    await loadInput(electronApp, window, fixtures.imagePath);
    await window.locator('#image-preview').focus();
    await window.keyboard.press('Enter');
    await expect(window.locator('#lightbox')).toHaveAttribute('open', '');
    await window.keyboard.press('Escape');
    await expect(window.locator('#lightbox')).not.toHaveAttribute('open', '');
    expect(await window.evaluate(() => document.activeElement?.id)).toBe('image-preview');
  });

  test('Basic mode sends the default settings; Advanced accepts full-width page ranges', async () => {
    const requestLog = path.join(scratch, 'requests.jsonl');
    // MOCK_PDF_PAGES: the mock checks page ranges against the PDF's pages, and '1-3,5' needs five.
    ({ electronApp, window } = await launchApp({ ...profile, env: { MOCK_REQUEST_LOG_FILE: requestLog, MOCK_PDF_PAGES: '5' } }));

    // Custom values in Advanced...
    await useAdvancedMode(window);
    await window.locator('#base-size').selectOption('640');
    await window.locator('#image-size').selectOption('1280');
    await window.locator('#crop-mode').uncheck();
    await window.locator('#pdf-page-range').fill('2');
    await expect(window.locator('#custom-settings-chip')).toBeVisible();

    // ...do not leak into Basic mode runs or queue adds.
    await window.locator('#ui-mode-basic-btn').click();
    await loadInput(electronApp, window, fixtures.pdfPath);
    await runOcrAndWait(window);
    await stubOpenDialog(electronApp, [fixtures.pdfPath]);
    await window.locator('#add-files-btn').click();
    await expect(window.locator('.queue-item')).toHaveCount(1);

    const basicRequests = readRequestLog(requestLog);
    expect(basicRequests.map((request) => request.route)).toEqual(['/ocr', '/queue/add']);
    for (const request of basicRequests) {
      expect(request).toMatchObject({ base_size: '1024', image_size: '768', crop_mode: 'true', pdf_page_range: null });
    }

    // An invalid range is caught before anything is sent (or the model loads).
    await useAdvancedMode(window);
    await window.locator('#pdf-page-range').fill('abc');
    await expect(window.locator('#pdf-page-range')).toHaveAttribute('aria-invalid', 'true');
    await window.locator('#ocr-btn').click();
    await expect(window.locator('.message-card.warning')).toContainText('PDF Pages');
    expect(readRequestLog(requestLog)).toHaveLength(2);

    // IME full-width input is normalized.
    await window.locator('#pdf-page-range').fill('１－３，５');
    await expect(window.locator('#pdf-page-range')).toHaveAttribute('aria-invalid', 'false');
    await window.locator('#pdf-page-range').blur();
    await expect(window.locator('#pdf-page-range')).toHaveValue('1-3,5');
    await runOcrAndWait(window);
    const advanced = readRequestLog(requestLog).at(-1);
    expect(advanced).toMatchObject({ route: '/ocr', base_size: '640', image_size: '1280', crop_mode: 'false', pdf_page_range: '1-3,5' });

    await window.locator('#reset-settings-btn').click();
    await expect(window.locator('#custom-settings-chip')).toBeHidden();
    await expect(window.locator('#image-size')).toHaveValue('768');
  });

  test("file names with '#', '?' and '%XX' preview, and View Boxes works", async () => {
    const names = ['a#b.png', '50%41.png', 'space name.png'];
    if (process.platform !== 'win32') {
      names.push('a?b.png');
    }
    // Decoys at the paths a raw-path URL would resolve to.
    fs.writeFileSync(path.join(scratch, 'a'), makePng(5, 5));
    fs.writeFileSync(path.join(scratch, '50A.png'), makePng(5, 5));
    for (const name of names) {
      fs.writeFileSync(path.join(scratch, name), makePng(64, 48, [250, 250, 250]));
    }
    ({ electronApp, window } = await launchApp(profile));
    await useAdvancedMode(window);

    for (const name of names) {
      await loadInput(electronApp, window, path.join(scratch, name));
      await expect.poll(() => window.evaluate(() => document.getElementById('image-preview').naturalWidth), { message: name }).toBe(64);
      await runOcrAndWait(window);
      await expect(window.locator('.ocr-box-group')).toHaveCount(2);
      await window.locator('#view-boxes-btn').click();
      await expect(window.locator('#lightbox')).toHaveAttribute('open', '');
      await expect.poll(() => window.evaluate(() => {
        const image = document.getElementById('lightbox-image');
        return image.src.startsWith('data:image/png') ? image.naturalWidth : 0;
      }), { message: name }).toBe(64);
      await window.keyboard.press('Escape');
      await expect(window.locator('#lightbox')).not.toHaveAttribute('open', '');
    }
    await expect(window.locator('.message-card.error')).toHaveCount(0);
    // Repeated runs replace the success message instead of stacking cards.
    await expect(window.locator('.message-card.success')).toHaveCount(1);
  });

  test("the 'ocr' type keeps lines with '<' and draws every box of a multi-box line", async () => {
    const result = ['Total < 100 EUR', 'a<b and c>d', 'Two-column line'].join('\n');
    const rawTokens = [
      '<|ref|>Total < 100 EUR<|/ref|><|det|>[[10, 20, 300, 40]]<|/det|>',
      '<|ref|>a<b and c>d<|/ref|><|det|>[[10, 50, 300, 70]]<|/det|>',
      '<|ref|>Two-column line<|/ref|><|det|>[[10, 80, 150, 100], [160, 80, 300, 100]]<|/det|>'
    ].join('\n');
    const responseFile = path.join(scratch, 'responses.json');
    writeJson(responseFile, { ocr: { result, raw_tokens: rawTokens } });
    const imagePath = path.join(scratch, 'receipt.png');
    fs.writeFileSync(imagePath, makePng(400, 300));
    ({ electronApp, window } = await launchApp({ ...profile, env: { MOCK_OCR_RESPONSE_FILE: responseFile } }));

    await window.locator('#prompt-type').selectOption('ocr');
    await loadInput(electronApp, window, imagePath);
    await runOcrAndWait(window);
    expect(await window.locator('#results-content').textContent()).toBe(result);
    await expect(window.locator('.ocr-box-group')).toHaveCount(4);
    await expect(window.locator('.ocr-box-label-text')).toHaveText(['Total < 100 EUR', 'a<b and c>d', 'Two-column line', 'Two-column line']);

    // The torch path (before the backend normalizes it) answers 'ocr' with a
    // result.mmd whose grounded lines were all removed: only line breaks are
    // left. The refs' text is shown and copied instead of a blank panel.
    writeJson(responseFile, { ocr: { result: '\n\n\n', raw_tokens: rawTokens } });
    await runOcrAndWait(window);
    const expected = ['Total < 100 EUR', 'a<b and c>d', 'Two-column line'].join('\n');
    expect(await window.locator('#results-content').textContent()).toBe(expected);
    expect(await window.evaluate(() => output.resultText)).toBe(expected);
    await expect(window.locator('.ocr-box-group')).toHaveCount(4);
  });

  test('right-to-left results get dir="auto" blocks and plaintext bidi in text modes', async () => {
    const responseFile = path.join(scratch, 'responses.json');
    const arabicText = 'مرحبا بالعالم: المبلغ 100 USD.\nHello world, line two.';
    writeJson(responseFile, {
      document: {
        result: '# فاتورة رقم 42\n\nالمبلغ المستحق: 100 USD.\n\n- البند الأول\n- second item\n\n> ملاحظة\n\n<table><tr><th>البند</th><th>السعر</th></tr><tr><td>قلم</td><td>5</td></tr></table>'
      },
      free: { result: arabicText, raw_tokens: arabicText }
    });
    ({ electronApp, window } = await launchApp({ ...profile, env: { MOCK_OCR_RESPONSE_FILE: responseFile } }));

    await loadInput(electronApp, window, fixtures.imagePath);
    await runOcrAndWait(window);
    const blocks = await window.evaluate(() => [...document.querySelectorAll('#results-content :is(p, h1, li, th, td)')]
      .map((element) => [element.tagName.toLowerCase(), element.getAttribute('dir'), getComputedStyle(element).direction, element.textContent.trim()]));
    expect(blocks.length).toBe(9);
    expect(blocks.filter(([, dir]) => dir !== 'auto')).toEqual([]);
    // Each block follows its own text: the English list item stays left-to-right.
    const directionOf = (text) => blocks.find((block) => block[3] === text)?.[2];
    expect(directionOf('فاتورة رقم 42')).toBe('rtl');
    expect(directionOf('البند الأول')).toBe('rtl');
    expect(directionOf('second item')).toBe('ltr');
    // Lists, quotes and tables take the direction of their first letter, so
    // Arabic tables run right to left and list markers sit on the right.
    const containers = await window.evaluate(() => [...document.querySelectorAll('#results-content :is(ul, blockquote, table)')]
      .map((element) => [element.tagName.toLowerCase(), element.getAttribute('dir')]));
    expect(containers).toEqual([['ul', 'rtl'], ['blockquote', 'rtl'], ['table', 'rtl']]);

    await window.locator('#prompt-type').selectOption('free');
    await runOcrAndWait(window);
    const style = await window.evaluate(() => {
      const results = document.getElementById('results-content');
      const computed = getComputedStyle(results);
      return { text: results.textContent, unicodeBidi: computed.unicodeBidi, textAlign: computed.textAlign };
    });
    expect(style).toEqual({ text: arabicText, unicodeBidi: 'plaintext', textAlign: 'start' });
  });

  test('long CJK and emoji overlay labels fit their background and are not cut mid-character', async () => {
    const japanese = '東京都千代田区丸の内一丁目九番一号 東京駅';
    const emojiLine = `${'x'.repeat(29)}👨‍👩‍👧 family label`;
    const rawTokens = [
      `<|ref|>${japanese}<|/ref|><|det|>[[20, 300, 980, 380]]<|/det|>`,
      `<|ref|>${emojiLine}<|/ref|><|det|>[[20, 500, 980, 580]]<|/det|>`
    ].join('\n');
    const responseFile = path.join(scratch, 'responses.json');
    writeJson(responseFile, { ocr: { result: `${japanese}\n${emojiLine}`, raw_tokens: rawTokens } });
    const imagePath = path.join(scratch, 'scan.png');
    fs.writeFileSync(imagePath, makePng(800, 600));
    ({ electronApp, window } = await launchApp({ ...profile, env: { MOCK_OCR_RESPONSE_FILE: responseFile } }));

    await window.locator('#prompt-type').selectOption('ocr');
    await loadInput(electronApp, window, imagePath);
    await runOcrAndWait(window);
    const labels = await window.evaluate(() => [...document.querySelectorAll('.ocr-box-group')].map((group) => {
      const text = group.querySelector('.ocr-box-label-text');
      return {
        text: text.textContent,
        lang: text.getAttribute('lang'),
        textWidth: text.getComputedTextLength(),
        backgroundWidth: Number(group.querySelector('.ocr-box-label-bg').getAttribute('width'))
      };
    }));
    expect(labels).toHaveLength(2);
    expect(labels[0]).toMatchObject({ text: japanese, lang: 'ja' });
    expect(labels[1].text).toBe(`${'x'.repeat(29)}👨‍👩‍👧…`);
    for (const label of labels) {
      expect(label.text).not.toContain('�');
      expect(label.backgroundWidth).toBeGreaterThanOrEqual(label.textWidth);
    }
    await expect(window.locator('#results-content')).toHaveAttribute('lang', 'ja');
  });

  test('Add Folder queues only real files and reports what it skipped', async () => {
    const folder = path.join(scratch, 'card');
    fs.mkdirSync(path.join(folder, 'sub'), { recursive: true });
    fs.writeFileSync(path.join(folder, 'real.png'), makePng(8, 8));
    fs.writeFileSync(path.join(folder, '._real.png'), Buffer.from([0x00, 0x05, 0x16, 0x07, 0, 0, 0, 0]));
    fs.writeFileSync(path.join(folder, '.hidden.png'), makePng(8, 8));
    fs.writeFileSync(path.join(folder, 'notes.txt'), 'not an image');
    fs.writeFileSync(path.join(folder, 'sub', 'inner.png'), makePng(8, 8));
    ({ electronApp, window } = await launchApp(profile));

    await stubOpenDialog(electronApp, [folder]);
    await window.locator('#add-folder-btn').click();
    await expect(window.locator('.queue-item-filename')).toHaveText(['real.png']);
    const message = window.locator('.message-card').last();
    await expect(message).toContainText('Added 1 file to the queue.');
    await expect(message).toContainText('Skipped 1 file: notes.txt (unsupported type).');
    await expect(message).toContainText('Ignored 2 hidden files.');
    await expect(message).toContainText('1 subfolder was not included.');
  });
});

test.describe('Results retention (D8)', () => {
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
    removeIsolatedProfile(profile);
  });

  async function setLimits(days, runs) {
    await useAdvancedMode(window);
    await window.locator('#retention-output-days').fill(String(days));
    await window.locator('#retention-max-runs').fill(String(runs));
  }

  test('Run Cleanup lists the runs first, Cancel deletes nothing, and Confirm deletes exactly the listed runs', async () => {
    const outputsDir = path.join(profile.dataDir, 'outputs');
    seedQueueRun(outputsDir, 'queue_20250101_000000', 90);
    seedQueueRun(outputsDir, 'queue_20250201_000000', 60);
    seedQueueRun(outputsDir, 'queue_20261201_000000', 1);
    const unrelated = path.join(outputsDir, 'images');
    writeFileEnsuringDir(path.join(unrelated, 'figure.png'), makePng(2, 2));
    fs.utimesSync(unrelated, new Date(Date.now() - 400 * DAY_MS), new Date(Date.now() - 400 * DAY_MS));
    ({ electronApp, window } = await launchApp(profile));
    await setLimits(30, 0);

    const dialog = window.locator('#retention-dialog');
    const listedIds = () => window.locator('#retention-dialog-rows tr').evaluateAll((rows) => rows.map((row) => row.dataset.runId));

    // A double click starts one cleanup: the second click neither opens a second
    // dialog nor cancels the first.
    await window.locator('#run-cleanup-btn').dblclick();
    await expect(dialog).toHaveAttribute('open', '');
    await window.waitForTimeout(400);
    await expect(dialog).toHaveAttribute('open', '');
    expect(await listedIds()).toEqual(['queue_20250101_000000', 'queue_20250201_000000']);
    await expect(window.locator('#retention-dialog-total')).toContainText('2 runs');
    await expect(window.locator('#retention-dialog-intro')).toContainText(outputsDir);
    await window.locator('#retention-dialog-cancel').click();
    await expect(dialog).not.toHaveAttribute('open', '');
    await expect(window.locator('#retention-status')).toHaveText('Nothing was deleted.');
    for (const name of ['queue_20250101_000000', 'queue_20250201_000000', 'queue_20261201_000000', 'images']) {
      expect(fs.existsSync(path.join(outputsDir, name)), name).toBe(true);
    }

    await window.locator('#run-cleanup-btn').click();
    await expect(dialog).toHaveAttribute('open', '');
    expect(await listedIds()).toEqual(['queue_20250101_000000', 'queue_20250201_000000']);
    // After the preview: a new matching run appears, and a listed run is used again.
    seedQueueRun(outputsDir, 'queue_20240101_000000', 120);
    const now = new Date();
    fs.utimesSync(path.join(outputsDir, 'queue_20250201_000000'), now, now);
    await window.locator('#retention-dialog-confirm').click();
    await expect(window.locator('#retention-status')).toContainText('Deleted 1 run');
    await expect(window.locator('#retention-status')).toContainText('Kept 1 run (changed since the preview)');

    expect(fs.existsSync(path.join(outputsDir, 'queue_20250101_000000'))).toBe(false);
    for (const name of ['queue_20250201_000000', 'queue_20261201_000000', 'queue_20240101_000000', 'images']) {
      expect(fs.existsSync(path.join(outputsDir, name)), name).toBe(true);
    }
  });

  test('a legacy 2.0.x policy deletes nothing at startup and keeps its limits on screen', async () => {
    const outputsDir = path.join(profile.dataDir, 'outputs');
    const runs = [];
    for (let index = 0; index < 45; index += 1) {
      runs.push(path.basename(seedQueueRun(outputsDir, `queue_2025${String(index).padStart(4, '0')}_000000`, 10 + index * 3)));
    }
    writeJson(path.join(profile.userDataDir, 'retention-policy.json'), {
      outputRetentionDays: 30,
      maxQueueRuns: 40,
      downloadCacheRetentionDays: 30,
      cleanupOnStartup: true
    });
    ({ electronApp, window } = await launchApp(profile));

    expect(runs.filter((name) => !fs.existsSync(path.join(outputsDir, name)))).toEqual([]);
    // Basic mode (the default) hides the retention panel, so the notice is in the message area.
    await expect(window.locator('body')).toHaveAttribute('data-ui-mode', 'basic');
    const notice = window.locator('#message-banner .message-card.warning');
    await expect(notice).toContainText('Cleanup at startup is paused');
    await expect(notice).toContainText('nothing was deleted at startup');
    // It stays while other messages come and go.
    await window.evaluate(() => {
      showMessage('first', 'info');
      showMessage('second', 'success');
    });
    await expect(notice).toBeVisible();
    await notice.getByRole('button', { name: 'Review retention settings' }).click();
    await expect(window.locator('body')).toHaveAttribute('data-ui-mode', 'advanced');
    await expect(window.locator('#retention-output-days')).toBeFocused();
    await expect(notice).toHaveCount(0);
    await useAdvancedMode(window);
    await expect(window.locator('#retention-output-days')).toHaveValue('30');
    await expect(window.locator('#retention-max-runs')).toHaveValue('40');
    await expect(window.locator('#retention-cleanup-startup')).not.toBeChecked();
    await expect(window.locator('#retention-status')).toContainText('Cleanup at startup is off until you turn it on again');

    // A confirmation that replaces a pending one cancels only the first: the
    // late close event of the first dialog must not cancel the second.
    const replaced = await window.evaluate(async () => {
      const first = confirmWithDialog({ title: 'First', intro: 'one', confirmLabel: 'OK' });
      void confirmWithDialog({ title: 'Second', intro: 'two', confirmLabel: 'OK' });
      const firstResult = await first;
      await new Promise((resolve) => setTimeout(resolve, 200));
      return {
        firstResult,
        open: document.getElementById('retention-dialog').open,
        title: document.getElementById('retention-dialog-title').textContent
      };
    });
    expect(replaced).toEqual({ firstResult: false, open: true, title: 'Second' });
    await window.locator('#retention-dialog-cancel').click();
    await expect(window.locator('#retention-dialog')).not.toHaveAttribute('open', '');
  });

  test('turning on cleanup at startup needs a confirmation that says what each launch deletes', async () => {
    const outputsDir = path.join(profile.dataDir, 'outputs');
    const policyFile = path.join(profile.userDataDir, 'retention-policy.json');
    ({ electronApp, window } = await launchApp(profile));
    await expect(window.locator('#retention-output-days')).toHaveValue('0');
    await expect(window.locator('#retention-max-runs')).toHaveValue('0');
    await setLimits(30, 0);

    const dialog = window.locator('#retention-dialog');
    await window.locator('#retention-cleanup-startup').click();
    await expect(dialog).toHaveAttribute('open', '');
    await expect(window.locator('#retention-dialog-intro')).toContainText('Every time the app starts');
    await expect(window.locator('#retention-dialog-intro')).toContainText('older than 30 days');
    await window.locator('#retention-dialog-cancel').click();
    await expect(window.locator('#retention-cleanup-startup')).not.toBeChecked();
    const afterCancel = fs.existsSync(policyFile) ? JSON.parse(fs.readFileSync(policyFile, 'utf-8')) : {};
    expect(afterCancel.cleanupOnStartup ?? false).toBe(false);

    await window.locator('#retention-cleanup-startup').click();
    await expect(dialog).toHaveAttribute('open', '');
    await window.locator('#retention-dialog-confirm').click();
    await expect(window.locator('#retention-cleanup-startup')).toBeChecked();
    const saved = JSON.parse(fs.readFileSync(policyFile, 'utf-8'));
    expect(saved).toMatchObject({
      cleanupOnStartup: true,
      outputRetentionDays: 30,
      maxQueueRuns: 0,
      startupCleanupConfirmedFor: { outputRetentionDays: 30, maxQueueRuns: 0 }
    });
    expect(typeof saved.startupCleanupConfirmedAt).toBe('string');

    // New limits need a new confirmation. A double click on Save Policy asks
    // once: the second click must not replace and cancel the pending dialog.
    await window.locator('#retention-output-days').fill('60');
    await window.locator('#save-retention-btn').dblclick();
    await expect(dialog).toHaveAttribute('open', '');
    await expect(window.locator('#retention-dialog-intro')).toContainText('older than 60 days');
    await window.waitForTimeout(400);
    await expect(dialog).toHaveAttribute('open', '');
    await window.locator('#retention-dialog-cancel').click();
    await expect(window.locator('#retention-status')).toHaveText('Nothing was saved.');
    expect(JSON.parse(fs.readFileSync(policyFile, 'utf-8'))).toMatchObject({ outputRetentionDays: 30, cleanupOnStartup: true });
    await window.locator('#retention-output-days').fill('30');

    // The confirmed policy runs at the next launch, on matching runs only.
    await electronApp.close();
    electronApp = null;
    seedQueueRun(outputsDir, 'queue_20250101_000000', 90);
    seedQueueRun(outputsDir, 'queue_20261201_000000', 1);
    ({ electronApp, window } = await launchApp(profile));
    expect(fs.existsSync(path.join(outputsDir, 'queue_20250101_000000'))).toBe(false);
    expect(fs.existsSync(path.join(outputsDir, 'queue_20261201_000000'))).toBe(true);
    // Reported in the message area (both modes) and in the retention panel.
    await expect(window.locator('#message-banner .message-card.info')).toContainText('Cleanup at startup');
    await expect(window.locator('#message-banner .message-card.info')).toContainText('Deleted 1 run');
    await useAdvancedMode(window);
    await expect(window.locator('#retention-status')).toContainText('At startup: Deleted 1 run');
  });
});
