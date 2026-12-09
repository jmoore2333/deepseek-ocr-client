#!/usr/bin/env node
/* eslint-disable no-console */
// npm run screenshots: the README screenshots in docs/screenshots/.
//
//   node scripts/capture-screenshots.js [--out <dir>]
//
// It launches the app from this checkout with the e2e mock backend
// (DEEPSEEK_MOCK_BACKEND=1), so no Python runtime or model is needed, in a
// throwaway profile: a new --user-data-dir and DEEPSEEK_OCR_DATA_DIR under the
// system temp folder, both deleted afterwards (tests/e2e/helpers.js builds the
// isolated launch, as for every e2e test). DEEPSEEK_OCR_BACKGROUND_WINDOW=1
// keeps the window hidden: it is never shown or focused, and on macOS the app
// gets no Dock icon. Chromium still renders the hidden page for
// webContents.capturePage(). The script stops if a window ever becomes visible
// or focused, or if a picture comes out blank; it never shows a window. Native
// dialogs are stubbed: file choices are answered by the script, and any other
// dialog is answered with Cancel and fails the run.
//
// The window content is set to 1440x900 and every picture is saved at that size:
//   ready.png              Basic mode, the OCR engine running and the model loaded
//   document-result.png    a page read in Document mode, its blocks on the page
//                          and a figure in the Markdown result
//   advanced-mode.png      the same result in Advanced mode, with a custom setting
//   queue-complete.png     a finished queue run
//   retention-cleanup.png  the list Run Cleanup shows before it deletes anything
// The pictures are written only when all five were taken.
//
// The sample page, its figure and the matching Markdown and boxes are made
// here. Two things are dressed for the pictures, in the page only: the GPU
// badge shows what an Apple Silicon Mac shows (the mock backend reports no
// GPU), and the temporary data folder is shown as the default macOS one.
// Everything else is the app's own UI.
//
// Needs `npm ci` (with Electron installed). On Linux it needs a display, for
// example `xvfb-run npm run screenshots`. Look at every picture before you
// commit it.
const fs = require('fs');
const path = require('path');
const { _electron: electron } = require('playwright');
const {
  APP_ROOT,
  buildLaunchArgs,
  buildLaunchEnv,
  createIsolatedProfile,
  removeIsolatedProfile,
  writeFileEnsuringDir
} = require('../tests/e2e/helpers');

const WIDTH = 1440;
const HEIGHT = 900;
const SHOT_NAMES = ['ready', 'document-result', 'advanced-mode', 'queue-complete', 'retention-cleanup'];
const DAY_MS = 24 * 60 * 60 * 1000;
const DEFAULT_OUT_DIR = path.join(APP_ROOT, 'docs', 'screenshots');
// What the pictures show instead of the temporary data folder.
const DISPLAY_DATA_DIR = '/Users/you/Library/Application Support/deepseek-ocr-client/ocr-data';
// What /health reports on an Apple Silicon Mac; the mock backend reports a CPU.
const DISPLAY_DEVICE = { device_state: 'mps', preferred_device: 'mps', runtime_backend: 'mlx' };
const DISPLAY_GPU_BADGE = /MLX/;
// The sample page, in CSS pixels (US Letter at 100 dpi).
const PAGE_WIDTH = 850;
const PAGE_HEIGHT = 1100;
const FIGURE_NAME = '0.jpg';
const PAGE_RANGE_EXAMPLE = '1-3,5';

function log(message) {
  console.log(`[screenshots] ${message}`);
}

function parseArgs(argv) {
  const options = { outDir: DEFAULT_OUT_DIR };
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === '--out' && argv[index + 1]) {
      options.outDir = path.resolve(argv[index + 1]);
      index += 1;
    } else if (arg === '--help' || arg === '-h') {
      console.log('Usage: node scripts/capture-screenshots.js [--out <dir>]   (default: docs/screenshots)');
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }
  return options;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitFor(what, check, { timeout = 30000, interval = 200 } = {}) {
  const deadline = Date.now() + timeout;
  let lastError = null;
  while (Date.now() < deadline) {
    try {
      if (await check()) {
        return;
      }
    } catch (error) {
      lastError = error;
    }
    await sleep(interval);
  }
  throw new Error(`Timed out waiting for ${what}${lastError ? ` (${lastError.message})` : ''}`);
}

function displayPath(filePath) {
  const relative = path.relative(process.cwd(), filePath);
  return relative && !relative.startsWith('..') && !path.isAbsolute(relative) ? relative : filePath;
}

// ---------- sample content ----------

const REPORT = {
  title: 'Community Garden Season Report 2026',
  meta: 'Prepared for the members’ meeting, 14 November 2026',
  summaryHeading: 'Summary',
  summary: 'Forty-two members tended 28 beds this season. The new drip irrigation on the east beds cut ' +
    'watering time by half, and the harvest grew by a fifth over last year. Surplus produce went to the ' +
    'food bank every Saturday from June to October.',
  tableHeading: 'Harvest by bed group',
  table: [
    ['Bed group', 'Main crops', 'Harvest (kg)'],
    ['North (1–8)', 'Tomatoes, beans', '412'],
    ['East (9–16)', 'Squash, herbs', '365'],
    ['South (17–22)', 'Potatoes, onions', '298'],
    ['West (23–28)', 'Greens, berries', '187']
  ],
  chart: [['Jun', 92], ['Jul', 214], ['Aug', 341], ['Sep', 386], ['Oct', 229]],
  caption: 'Figure 1. Monthly harvest across all beds (kg).',
  nextHeading: 'Next season',
  next: 'The committee proposes two new raised beds for members with limited mobility and a shared ' +
    'compost station by the west gate. Both will be voted on at the February meeting.'
};

function escapeHtml(text) {
  return String(text).replace(/[&<>"]/g, (char) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[char]);
}

function chartSvg() {
  const max = 400;
  const bars = REPORT.chart.map(([label, value], index) => {
    const height = Math.round((value / max) * 160);
    const x = 60 + index * 92;
    return `<rect x="${x}" y="${190 - height}" width="56" height="${height}" fill="#3f7d5a"/>` +
      `<text x="${x + 28}" y="${182 - height}" text-anchor="middle" font-size="13" fill="#1d2a22">${value}</text>` +
      `<text x="${x + 28}" y="212" text-anchor="middle" font-size="13" fill="#1d2a22">${label}</text>`;
  }).join('');
  return '<svg xmlns="http://www.w3.org/2000/svg" width="520" height="222" viewBox="0 0 520 222">' +
    '<line x1="40" y1="190" x2="510" y2="190" stroke="#1d2a22" stroke-width="1.5"/>' +
    '<line x1="40" y1="16" x2="40" y2="190" stroke="#1d2a22" stroke-width="1.5"/>' +
    `${bars}</svg>`;
}

// Blocks carry data-ref (the model's block type). The margins leave room for
// the type labels the app draws above each box.
function reportHtml() {
  const rows = REPORT.table.map((row, index) => {
    const cell = index === 0 ? 'th' : 'td';
    return `<tr>${row.map((value) => `<${cell}>${escapeHtml(value)}</${cell}>`).join('')}</tr>`;
  }).join('');
  return `<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    html, body { margin: 0; background: #fff; }
    body { width: ${PAGE_WIDTH}px; height: ${PAGE_HEIGHT}px; box-sizing: border-box; padding: 76px 84px;
      font: 16px/1.5 Georgia, 'Times New Roman', serif; color: #1d2a22; }
    h1 { font-size: 27px; line-height: 1.25; margin: 0 0 18px; }
    .meta { font-style: italic; color: #4a5a50; margin: 0 0 30px; }
    h2 { font-size: 19px; margin: 30px 0 16px; }
    p { margin: 0; }
    table { border-collapse: collapse; }
    th, td { border: 1px solid #9aa79e; padding: 5px 14px; text-align: left; }
    td:last-child, th:last-child { text-align: right; }
    figure { margin: 34px 0 0; width: 520px; }
    figcaption { font-size: 14px; margin-top: 18px; color: #33423a; }
  </style></head><body>
    <h1 data-ref="title">${escapeHtml(REPORT.title)}</h1>
    <p class="meta" data-ref="text">${escapeHtml(REPORT.meta)}</p>
    <h2 data-ref="sub_title">${escapeHtml(REPORT.summaryHeading)}</h2>
    <p data-ref="text">${escapeHtml(REPORT.summary)}</p>
    <h2 data-ref="sub_title">${escapeHtml(REPORT.tableHeading)}</h2>
    <table data-ref="table">${rows}</table>
    <figure><div id="figure" data-ref="image">${chartSvg()}</div>
      <figcaption data-ref="image_caption">${escapeHtml(REPORT.caption)}</figcaption></figure>
    <h2 data-ref="sub_title">${escapeHtml(REPORT.nextHeading)}</h2>
    <p data-ref="text">${escapeHtml(REPORT.next)}</p>
  </body></html>`;
}

// What the model answers for the page in Document mode.
function reportMarkdown() {
  const [header, ...rows] = REPORT.table;
  const tableLines = [
    `| ${header.join(' | ')} |`,
    `| ${header.map((_, index) => (index === header.length - 1 ? '---:' : '---')).join(' | ')} |`,
    ...rows.map((row) => `| ${row.join(' | ')} |`)
  ];
  return [
    `# ${REPORT.title}`,
    `*${REPORT.meta}*`,
    `## ${REPORT.summaryHeading}`,
    REPORT.summary,
    `## ${REPORT.tableHeading}`,
    tableLines.join('\n'),
    `![](images/${FIGURE_NAME})`,
    REPORT.caption,
    `## ${REPORT.nextHeading}`,
    REPORT.next
  ].join('\n\n');
}

// Grounding tokens (boxes on DeepSeek's 0-999 page grid) for the page's blocks.
function reportRawTokens(blocks) {
  return blocks.map((block) => {
    const box = [
      Math.round((block.left / PAGE_WIDTH) * 999),
      Math.round((block.top / PAGE_HEIGHT) * 999),
      Math.round((block.right / PAGE_WIDTH) * 999),
      Math.round((block.bottom / PAGE_HEIGHT) * 999)
    ];
    return `<|ref|>${block.ref}<|/ref|><|det|>[[${box.join(', ')}]]<|/det|>\n${block.text}`;
  }).join('\n\n');
}

/**
 * Renders the sample page in a hidden helper window of the app (never shown)
 * and writes the page as PNG and as PDF, the figure as JPEG, and the mock
 * backend's Document-mode answer (Markdown and boxes).
 */
async function writeSampleDocument(electronApp, fixtures) {
  const rendered = await electronApp.evaluate(async ({ BrowserWindow }, { html, width, height }) => {
    const capture = async (contents, rect) => {
      // capturePage of a hidden window can fail once before its first frame.
      let lastError = null;
      for (let attempt = 0; attempt < 5; attempt += 1) {
        try {
          const image = rect ? await contents.capturePage(rect) : await contents.capturePage();
          if (!image.isEmpty()) {
            return image;
          }
          lastError = new Error('empty image');
        } catch (error) {
          lastError = error;
        }
        await new Promise((resolve) => setTimeout(resolve, 300));
      }
      throw new Error(`Could not capture the sample page: ${lastError.message}`);
    };
    const helper = new BrowserWindow({
      show: false,
      width,
      height,
      useContentSize: true,
      webPreferences: { sandbox: true, contextIsolation: true, backgroundThrottling: false }
    });
    try {
      await helper.loadURL(`data:text/html;charset=utf-8,${encodeURIComponent(html)}`);
      await helper.webContents.executeJavaScript('document.fonts.ready.then(() => true)');
      const blocks = await helper.webContents.executeJavaScript(`Array.from(document.querySelectorAll('[data-ref]')).map((element) => {
        const rect = element.getBoundingClientRect();
        return { ref: element.dataset.ref, text: element.innerText.trim(), left: rect.left - 4, top: rect.top - 3,
          right: rect.right + 4, bottom: rect.bottom + 3 };
      })`);
      const figureRect = await helper.webContents.executeJavaScript(`(() => {
        const rect = document.getElementById('figure').getBoundingClientRect();
        return { x: Math.floor(rect.left), y: Math.floor(rect.top), width: Math.ceil(rect.width), height: Math.ceil(rect.height) };
      })()`);
      const page = await capture(helper.webContents);
      const figure = await capture(helper.webContents, figureRect);
      const pdf = await helper.webContents.printToPDF({ pageSize: 'Letter', printBackground: true, margins: { marginType: 'none' } });
      return {
        blocks,
        page: page.toPNG().toString('base64'),
        figure: figure.toJPEG(90).toString('base64'),
        pdf: Buffer.from(pdf).toString('base64'),
        visible: helper.isVisible()
      };
    } finally {
      helper.destroy();
    }
  }, { html: reportHtml(), width: PAGE_WIDTH, height: PAGE_HEIGHT });
  if (rendered.visible) {
    throw new Error('The helper window became visible; stopping.');
  }
  fs.mkdirSync(fixtures.figuresDir, { recursive: true });
  fs.writeFileSync(fixtures.reportPng, Buffer.from(rendered.page, 'base64'));
  fs.writeFileSync(fixtures.reportPdf, Buffer.from(rendered.pdf, 'base64'));
  fs.writeFileSync(path.join(fixtures.figuresDir, FIGURE_NAME), Buffer.from(rendered.figure, 'base64'));
  fs.writeFileSync(fixtures.markdownFile, reportMarkdown(), 'utf-8');
  fs.writeFileSync(fixtures.responseFile, JSON.stringify({ document: { raw_tokens: reportRawTokens(rendered.blocks) } }), 'utf-8');
  for (const name of fixtures.queueImages) {
    fs.copyFileSync(fixtures.reportPng, path.join(fixtures.dir, name));
  }
}

function localStamp(date) {
  const pad = (value, size = 2) => String(value).padStart(size, '0');
  return `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}_` +
    `${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}_${pad(date.getMilliseconds(), 3)}`;
}

// Older run folders, laid out like the backend's, so Run Cleanup has something to list.
function seedOlderRuns(outputsDir) {
  const runs = [
    { prefix: 'queue_', ageDays: 96, items: 12 },
    { prefix: 'single_', ageDays: 81, items: 1 },
    { prefix: 'queue_', ageDays: 64, items: 5 },
    { prefix: 'single_', ageDays: 47, items: 1 },
    { prefix: 'queue_', ageDays: 12, items: 3 }
  ];
  for (const run of runs) {
    const when = new Date(Date.now() - run.ageDays * DAY_MS - 3 * 60 * 60 * 1000);
    const runDir = path.join(outputsDir, `${run.prefix}${localStamp(when)}`);
    const itemDirs = run.prefix === 'queue_'
      ? Array.from({ length: run.items }, (_, index) => path.join(runDir, `file_${String(index + 1).padStart(3, '0')}_scan_${index + 1}`))
      : [runDir];
    for (const itemDir of itemDirs) {
      writeFileEnsuringDir(path.join(itemDir, 'result.mmd'), `# Scan\n\n${'Sample text. '.repeat(400)}\n`);
      writeFileEnsuringDir(path.join(itemDir, 'raw_tokens.txt'), 'x'.repeat(48 * 1024));
      for (const name of fs.readdirSync(itemDir)) {
        fs.utimesSync(path.join(itemDir, name), when, when);
      }
      fs.utimesSync(itemDir, when, when);
    }
    fs.utimesSync(runDir, when, when);
  }
}

function countRunFolders(outputsDir, prefix) {
  try {
    return fs.readdirSync(outputsDir, { withFileTypes: true })
      .filter((entry) => entry.isDirectory() && entry.name.startsWith(prefix)).length;
  } catch (error) {
    return 0;
  }
}

// ---------- main-process helpers ----------

// Every native dialog answers Cancel unless the script queued an answer for
// showOpenDialog; unexpected dialogs are recorded and fail the run.
async function stubDialogs(electronApp) {
  await electronApp.evaluate(({ dialog }) => {
    globalThis.screenshotDialogs = { openAnswers: [], unexpected: [] };
    const state = globalThis.screenshotDialogs;
    const titleOf = (args) => {
      const options = args.find((arg) => arg && typeof arg === 'object' && !arg.webContents) || {};
      return options.title || options.message || 'untitled';
    };
    dialog.showOpenDialog = async (...args) => {
      if (state.openAnswers.length > 0) {
        return { canceled: false, filePaths: state.openAnswers.shift() };
      }
      state.unexpected.push(`open: ${titleOf(args)}`);
      return { canceled: true, filePaths: [] };
    };
    dialog.showSaveDialog = async (...args) => {
      state.unexpected.push(`save: ${titleOf(args)}`);
      return { canceled: true };
    };
    dialog.showMessageBox = async (...args) => {
      const options = args.find((arg) => arg && typeof arg === 'object' && Array.isArray(arg.buttons)) || {};
      state.unexpected.push(`message: ${titleOf(args)}`);
      const cancelId = typeof options.cancelId === 'number' ? options.cancelId : Math.max(0, (options.buttons || []).length - 1);
      return { response: cancelId, checkboxChecked: false };
    };
    dialog.showMessageBoxSync = (...args) => {
      const options = args.find((arg) => arg && typeof arg === 'object' && Array.isArray(arg.buttons)) || {};
      state.unexpected.push(`message: ${titleOf(args)}`);
      return typeof options.cancelId === 'number' ? options.cancelId : Math.max(0, (options.buttons || []).length - 1);
    };
    dialog.showErrorBox = (title) => {
      state.unexpected.push(`error: ${title}`);
    };
  });
}

async function answerNextOpenDialog(electronApp, filePaths) {
  await electronApp.evaluate((electronModule, paths) => {
    globalThis.screenshotDialogs.openAnswers.push(paths);
  }, filePaths);
}

async function assertNoUnexpectedDialogs(electronApp) {
  const unexpected = await electronApp.evaluate(() => globalThis.screenshotDialogs.unexpected.slice());
  if (unexpected.length > 0) {
    throw new Error(`Unexpected native dialogs (answered with Cancel): ${unexpected.join('; ')}`);
  }
}

async function assertHidden(electronApp, when) {
  const windows = await electronApp.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().map((win) => ({
    visible: win.isVisible(),
    focused: win.isFocused()
  })));
  if (windows.some((win) => win.visible || win.focused)) {
    await electronApp.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().forEach((win) => win.hide()));
    throw new Error(`A window became visible or focused ${when}; stopping.`);
  }
}

// ---------- page helpers ----------

// Make the GPU badge show what an Apple Silicon Mac shows, for every later
// status refresh too: the renderer looks renderGpuStatus up on each call.
async function dressGpuBadge(window) {
  const installed = await window.evaluate((device) => {
    if (typeof window.renderGpuStatus !== 'function') {
      return false;
    }
    if (!window.screenshotGpuBadge) {
      const original = window.renderGpuStatus;
      window.renderGpuStatus = (data) => original({ ...data, ...device });
      window.screenshotGpuBadge = true;
    }
    return true;
  }, DISPLAY_DEVICE);
  if (!installed) {
    throw new Error('renderer.js has no global renderGpuStatus any more; update dressGpuBadge() in this script.');
  }
  const status = await window.evaluate(() => window.appAPI.checkServerStatus());
  await window.evaluate((data) => window.renderGpuStatus(data), (status && status.data) || {});
  await waitFor('the GPU badge', async () => DISPLAY_GPU_BADGE.test(await window.locator('#gpu-status').textContent()));
}

// Shows the temporary data folder as the default macOS one (replace: true),
// or only counts the text nodes that still show it (replace: false).
async function dressPaths(window, dataDir, { replace }) {
  const replacements = [...new Set([fs.realpathSync(dataDir), dataDir])]
    .sort((a, b) => b.length - a.length)
    .map((from) => [from, DISPLAY_DATA_DIR]);
  return window.evaluate(({ pairs, doReplace }) => {
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    let found = 0;
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      if (!pairs.some(([from]) => node.nodeValue.includes(from))) {
        continue;
      }
      found += 1;
      if (doReplace) {
        let text = node.nodeValue;
        for (const [from, to] of pairs) {
          text = text.split(from).join(to);
        }
        node.nodeValue = text;
      }
    }
    return found;
  }, { pairs: replacements, doReplace: replace });
}

async function captureWindowImage(electronApp) {
  return electronApp.evaluate(async ({ BrowserWindow }, { width, height }) => {
    const win = BrowserWindow.getAllWindows().find((candidate) => candidate.webContents.getURL().endsWith('/index.html'));
    if (!win) {
      throw new Error('The app window was not found.');
    }
    let image = null;
    let lastError = null;
    // capturePage of a hidden window can fail now and then (UnknownVizError); try again.
    for (let attempt = 0; attempt < 5 && !image; attempt += 1) {
      try {
        const candidate = await win.webContents.capturePage();
        if (!candidate.isEmpty()) {
          image = candidate;
        } else {
          lastError = new Error('empty image');
        }
      } catch (error) {
        lastError = error;
      }
      if (!image) {
        await new Promise((resolve) => setTimeout(resolve, 300));
      }
    }
    if (!image) {
      throw new Error(`capturePage failed: ${lastError.message}`);
    }
    const capturedSize = image.getSize();
    if (capturedSize.width !== width || capturedSize.height !== height) {
      image = image.resize({ width, height, quality: 'best' });
    }
    // Blank check: a rendered page has many colours and no single colour covers it.
    const bitmap = image.toBitmap();
    const counts = new Map();
    let samples = 0;
    for (let offset = 0; offset + 3 < bitmap.length; offset += 4 * 97) {
      const key = bitmap.readUInt32LE(offset);
      counts.set(key, (counts.get(key) || 0) + 1);
      samples += 1;
    }
    return {
      png: image.toPNG().toString('base64'),
      capturedSize,
      colours: counts.size,
      dominantShare: samples ? Math.max(0, ...counts.values()) / samples : 1
    };
  }, { width: WIDTH, height: HEIGHT });
}

async function capture(context, name) {
  const { electronApp, window, dataDir, shots } = context;
  await dressGpuBadge(window);
  let shot = null;
  for (let attempt = 0; attempt < 3 && !shot; attempt += 1) {
    await dressPaths(window, dataDir, { replace: true });
    // Let the page settle; a hidden page gets no animation frames to wait for.
    await sleep(500);
    const candidate = await captureWindowImage(electronApp);
    // A status refresh can re-render a path or the badge between dressing and capturing.
    if (await dressPaths(window, dataDir, { replace: false }) === 0 &&
      DISPLAY_GPU_BADGE.test(await window.locator('#gpu-status').textContent())) {
      shot = candidate;
    }
  }
  if (!shot) {
    throw new Error(`${name}: the page kept showing the temporary data folder or the mock GPU badge.`);
  }
  await assertHidden(electronApp, `while capturing ${name}`);
  if (shot.colours < 64 || shot.dominantShare > 0.9) {
    throw new Error(`${name} looks blank (${shot.colours} colours, ${(shot.dominantShare * 100).toFixed(1)}% one colour): ` +
      'the hidden window was not rendered. Stopping without showing it.');
  }
  shots.set(name, Buffer.from(shot.png, 'base64'));
  log(`${name}.png captured (${shot.capturedSize.width}x${shot.capturedSize.height}, ${shot.colours} colours in the sample)`);
}

async function setMode(window, mode) {
  await window.locator(`#ui-mode-${mode}-btn`).click();
  await waitFor(`${mode} mode`, async () => (await window.locator('body').getAttribute('data-ui-mode')) === mode);
}

async function clearSelectedFile(window) {
  const clear = window.locator('#clear-btn');
  if (await clear.isVisible()) {
    await clear.click();
    await waitFor('the selection to clear', async () => !(await clear.isVisible()));
  }
}

async function chooseFile(electronApp, window, filePath) {
  await clearSelectedFile(window);
  await answerNextOpenDialog(electronApp, [filePath]);
  await window.locator('#select-btn').click();
  await waitFor(`${path.basename(filePath)} to be selected`, async () =>
    (await window.locator('#selected-file-label').textContent()).includes(path.basename(filePath)));
}

async function queueStatus(window) {
  const result = await window.evaluate(() => window.appAPI.getQueueStatus());
  if (!result || !result.success) {
    throw new Error(`The queue status is unavailable: ${JSON.stringify(result)}`);
  }
  return result.data;
}

// ---------- the run ----------

async function captureAll() {
  const profile = createIsolatedProfile();
  const outputsDir = path.join(profile.dataDir, 'outputs');
  const fixturesDir = path.join(profile.root, 'fixtures');
  const fixtures = {
    dir: fixturesDir,
    reportPng: path.join(fixturesDir, 'season-report.png'),
    reportPdf: path.join(fixturesDir, 'season-report.pdf'),
    figuresDir: path.join(fixturesDir, 'figures'),
    markdownFile: path.join(fixturesDir, 'document.md'),
    responseFile: path.join(fixturesDir, 'ocr-response.json'),
    queueImages: ['invoice-2026-0412.png', 'lease-agreement-p1.png', 'lease-agreement-p2.png']
  };
  fs.mkdirSync(fixturesDir, { recursive: true });
  seedOlderRuns(outputsDir);

  const env = {
    ...buildLaunchEnv(profile.dataDir, {
      MOCK_DOCUMENT_MARKDOWN_FILE: fixtures.markdownFile,
      MOCK_DOCUMENT_FIGURES_DIR: fixtures.figuresDir,
      MOCK_OCR_RESPONSE_FILE: fixtures.responseFile
    }),
    // Always in the background, whatever the e2e switches say.
    DEEPSEEK_OCR_BACKGROUND_WINDOW: '1'
  };
  delete env.DEEPSEEK_OCR_E2E_SHOW_WINDOW;
  const args = buildLaunchArgs(profile.userDataDir);
  if (!args.includes(`--user-data-dir=${profile.userDataDir}`) || env.DEEPSEEK_OCR_DATA_DIR !== profile.dataDir ||
    env.DEEPSEEK_MOCK_BACKEND !== '1') {
    throw new Error('The launch is not isolated; stopping before Electron starts.');
  }

  const shots = new Map();
  let electronApp = null;
  try {
    log(`Temporary profile: ${profile.root}`);
    electronApp = await electron.launch({ args, cwd: APP_ROOT, env });
    const window = await electronApp.firstWindow();
    const userData = await electronApp.evaluate(({ app }) => app.getPath('userData'));
    if (path.resolve(userData) !== path.resolve(profile.userDataDir)) {
      throw new Error(`The app uses ${userData}, not the temporary profile; stopping.`);
    }
    await assertHidden(electronApp, 'at launch');
    await stubDialogs(electronApp);
    await electronApp.evaluate(({ BrowserWindow }, { width, height }) => {
      const win = BrowserWindow.getAllWindows().find((candidate) => candidate.webContents.getURL().endsWith('/index.html'));
      win.setContentSize(width, height);
    }, { width: WIDTH, height: HEIGHT });
    const context = { electronApp, window, dataDir: profile.dataDir, shots };

    await waitFor('the OCR engine to start', async () =>
      (await window.evaluate(() => window.appAPI.getStartupStatus())).state === 'ready', { timeout: 60000 });
    await writeSampleDocument(electronApp, fixtures);

    // Basic mode, model loaded.
    await setMode(window, 'basic');
    await waitFor('Load Model to be enabled', async () => window.locator('#load-model-btn').isEnabled());
    await window.locator('#load-model-btn').click();
    await waitFor('the model to load', async () => {
      const status = await window.evaluate(() => window.appAPI.checkServerStatus());
      return Boolean(status && status.success && status.data && status.data.model_loaded) &&
        /loaded/i.test(await window.locator('#model-status').textContent());
    });
    await waitFor('Add Files to be enabled', async () => window.locator('#add-files-btn').isEnabled());
    // The startup panel says "ready" for a moment, then hides.
    await waitFor('the startup panel to hide', async () => !(await window.locator('#startup-panel').isVisible()), { timeout: 10000 })
      .catch(() => log('The startup panel is still shown; capturing anyway.'));
    await capture(context, 'ready');

    // A page read in Document mode, scrolled to its figure.
    await chooseFile(electronApp, window, fixtures.reportPng);
    await window.locator('#prompt-type').selectOption('document');
    const singleRuns = countRunFolders(outputsDir, 'single_');
    await window.locator('#ocr-btn').click();
    await waitFor('the OCR result with its figure', async () => countRunFolders(outputsDir, 'single_') > singleRuns &&
      await window.locator('#copy-btn').isVisible() &&
      await window.evaluate((title) => {
        const results = document.getElementById('results-content');
        const images = Array.from(results.querySelectorAll('img'));
        return results.textContent.includes(title) && images.length > 0 &&
          images.every((image) => image.complete && image.naturalWidth > 0);
      }, REPORT.title), { timeout: 60000 });
    await window.evaluate(() => document.querySelector('#results-content img').scrollIntoView({ block: 'center' }));
    await capture(context, 'document-result');

    // Advanced mode: the extra settings, a custom page range and the result's extra views.
    await window.evaluate(() => { document.getElementById('results-content').scrollTop = 0; });
    await setMode(window, 'advanced');
    await window.locator('#pdf-page-range').fill(PAGE_RANGE_EXAMPLE);
    await waitFor('the Custom settings chip', async () => window.locator('#custom-settings-chip').isVisible());
    await capture(context, 'advanced-mode');

    // A finished queue run, in Basic mode with no file selected.
    await window.locator('#reset-settings-btn').click();
    await setMode(window, 'basic');
    await clearSelectedFile(window);
    const queueFiles = [fixtures.reportPdf, ...fixtures.queueImages.map((name) => path.join(fixturesDir, name))];
    await answerNextOpenDialog(electronApp, queueFiles);
    await window.locator('#add-files-btn').click();
    await waitFor('the queued files', async () => (await queueStatus(window)).total === queueFiles.length);
    await waitFor('Process Queue to be enabled', async () => window.locator('#process-queue-btn').isEnabled());
    await window.locator('#process-queue-btn').click();
    await waitFor('the queue run to finish', async () => {
      const status = await queueStatus(window);
      return !status.is_processing && status.completed === queueFiles.length &&
        /complete/i.test(await window.locator('.queue-summary-title').first().textContent({ timeout: 1000 }));
    }, { timeout: 90000 });
    await capture(context, 'queue-complete');

    // Run Cleanup lists the runs it would delete and waits for a confirmation.
    await setMode(window, 'advanced');
    await window.locator('#retention-output-days').fill('30');
    await window.locator('#retention-max-runs').fill('0');
    await window.locator('#run-cleanup-btn').click();
    await waitFor('the cleanup list', async () =>
      (await window.locator('#retention-dialog').getAttribute('open')) !== null &&
      (await window.locator('#retention-dialog-rows tr').count()) > 0);
    await capture(context, 'retention-cleanup');
    await window.locator('#retention-dialog-cancel').click();
    await waitFor('the cleanup list to close', async () => (await window.locator('#retention-dialog').getAttribute('open')) === null);

    await assertNoUnexpectedDialogs(electronApp);
    await assertHidden(electronApp, 'at the end');
  } finally {
    if (electronApp) {
      await electronApp.close().catch((error) => log(`Closing the app failed: ${error.message}`));
    }
    removeIsolatedProfile(profile);
  }
  return shots;
}

async function main() {
  const { outDir } = parseArgs(process.argv.slice(2));
  const shots = await captureAll();
  const missing = SHOT_NAMES.filter((name) => !shots.has(name));
  if (missing.length > 0) {
    throw new Error(`Not captured: ${missing.join(', ')}`);
  }
  fs.mkdirSync(outDir, { recursive: true });
  for (const name of SHOT_NAMES) {
    fs.writeFileSync(path.join(outDir, `${name}.png`), shots.get(name));
  }
  log(`Wrote ${SHOT_NAMES.length} pictures to ${displayPath(outDir)}. Look at every one before you commit them.`);
}

main().catch((error) => {
  console.error(`[screenshots] ${error.stack || error.message}`);
  process.exit(1);
});
