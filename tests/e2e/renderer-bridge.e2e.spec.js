// The renderer reaches the backend only through main: IPC for data, the
// ocr-backend: scheme for images, and a CSP that blocks everything else.
// Untrusted OCR markdown is rendered without active content.
const fs = require('fs');
const path = require('path');
const { test, expect } = require('@playwright/test');
const {
  PNG_1X1,
  chooseFilesInApp,
  createFixtures,
  createIsolatedProfile,
  launchApp,
  readDiscoveryFile,
  removeDirQuietly,
  removeIsolatedProfile,
  writeFileEnsuringDir
} = require('./helpers');

const MALICIOUS_MARKDOWN = [
  '# Quarterly report',
  '',
  '<script>window.__pwned = "script";</script>',
  '',
  '<iframe src="https://example.invalid/frame"></iframe>',
  '',
  '<meta http-equiv="refresh" content="0;url=https://example.invalid/">',
  '',
  '<form action="https://example.invalid/collect"><input name="q"><button>Send</button></form>',
  '',
  '<img src="x" onerror="window.__pwned = \'onerror\'">',
  '',
  '[markdown link](javascript:window.__pwned=\'markdown-link\')',
  '',
  '<a href="javascript:window.__pwned=\'html-link\'">html link</a>',
  '',
  '<a href="https://example.invalid/page" target="_blank">external link</a>',
  '',
  '<svg><script>window.__pwned = "svg";</script></svg>',
  '',
  // Would press the app's own Restart OCR engine button, or stand in for an app element.
  '<label for="restart-backend-btn" class="btn btn-primary">Download the attachment</label>',
  '',
  '<p id="ocr-btn" name="ocr-btn">same id as the OCR button</p>',
  '',
  '<table><tr><th colspan="2">Totals</th></tr><tr><td rowspan="2">Q1</td><td>10</td></tr><tr><td>20</td></tr></table>',
  '',
  '![figure](images/figure%201.png)',
  '',
  '![tracker](https://example.invalid/pixel.png)',
  ''
].join('\n');

test.describe('Renderer bridge', () => {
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

  test('the renderer cannot reach the backend directly; images come through ocr-backend:', async () => {
    writeFileEnsuringDir(path.join(profile.dataDir, 'outputs', 'single_1', 'images', 'figure 1.png'), PNG_1X1);
    // A PDF page stays on screen (current_page_image) while the model call is held.
    const holdFile = path.join(profile.root, 'hold-inference');
    ({ electronApp, window } = await launchApp({ ...profile, env: { MOCK_INFERENCE_HOLD_FILE: holdFile } }));
    const record = readDiscoveryFile(profile.userDataDir);

    // The preload exposes only IPC wrappers, and no Node.
    const surface = await window.evaluate(() => ({
      keys: Object.keys(window.appAPI),
      require: typeof window.require,
      process: typeof window.process
    }));
    expect(surface.keys).toEqual(expect.arrayContaining(['getProgress', 'getBackendState', 'onBackendState', 'restartBackend']));
    expect(surface.keys).not.toContain('renderMarkdown');
    expect(surface.keys).not.toContain('basename');
    expect(surface.keys).not.toContain('extname');
    expect(surface.require).toBe('undefined');
    expect(surface.process).toBe('undefined');

    const progress = await window.evaluate(() => window.appAPI.getProgress());
    expect(progress.status).toBe('idle');

    fs.writeFileSync(holdFile, 'held\n');
    await chooseFilesInApp(electronApp, window, [fixtures.pdfPath]);
    await window.evaluate((pdfPath) => {
      window.__heldOcr = window.appAPI.performOCR({
        imagePath: pdfPath, promptType: 'document', baseSize: 1024, imageSize: 640, cropMode: true
      });
    }, fixtures.pdfPath);
    await expect
      .poll(async () => (await window.evaluate(() => window.appAPI.getProgress())).current_page_image || '')
      .not.toBe('');

    // A direct request is stopped by the CSP before it leaves the renderer.
    const directFetch = await window.evaluate(async (url) => {
      const violation = new Promise((resolve) => {
        document.addEventListener('securitypolicyviolation', (event) => resolve(event.effectiveDirective), { once: true });
        setTimeout(() => resolve('none'), 5000);
      });
      let outcome;
      try {
        await fetch(url);
        outcome = 'fetched';
      } catch (error) {
        outcome = 'blocked';
      }
      return { outcome, directive: await violation };
    }, `${record.url}/health`);
    expect(directFetch).toEqual({ outcome: 'blocked', directive: 'connect-src' });

    const imageWidths = await window.evaluate((sources) => Promise.all(sources.map((src) => new Promise((resolve) => {
      const image = new Image();
      image.onload = () => resolve(image.naturalWidth);
      image.onerror = () => resolve(-1);
      image.src = src;
    }))), [
      'ocr-backend://local/current_page_image?t=1',
      'ocr-backend://local/outputs/single_1/images/figure%201.png?t=2',
      'ocr-backend://local/outputs/single_1/images/missing.png?t=3'
    ]);
    expect(imageWidths).toEqual([1, 1, -1]);

    // The scheme serves only the two allowed paths.
    const statuses = await electronApp.evaluate(async ({ net }, urls) => {
      const results = {};
      for (const url of urls) {
        const response = await net.fetch(url);
        results[url] = { status: response.status, cacheControl: response.headers.get('cache-control') };
      }
      return results;
    }, [
      'ocr-backend://local/current_page_image?t=1',
      'ocr-backend://local/outputs/single_1/images/figure%201.png',
      'ocr-backend://local/../x',
      'ocr-backend://local/etc/passwd',
      'ocr-backend://local/health',
      'ocr-backend://local/outputs/%2e%2e/%2e%2e/backend.json',
      'ocr-backend://local/outputs/images/..%2f..%2f..%2fuser-data%2fbackend.json',
      'ocr-backend://local/outputs/images/..%5c..%5cbackend.json',
      'ocr-backend://local/current_page_image?url=http://example.invalid/',
      'ocr-backend://elsewhere/current_page_image'
    ]);
    expect(Object.fromEntries(Object.entries(statuses).map(([url, { status }]) => [url, status]))).toEqual({
      'ocr-backend://local/current_page_image?t=1': 200,
      'ocr-backend://local/outputs/single_1/images/figure%201.png': 200,
      'ocr-backend://local/../x': 404,
      'ocr-backend://local/etc/passwd': 404,
      'ocr-backend://local/health': 404,
      'ocr-backend://local/outputs/%2e%2e/%2e%2e/backend.json': 404,
      'ocr-backend://local/outputs/images/..%2f..%2f..%2fuser-data%2fbackend.json': 404,
      'ocr-backend://local/outputs/images/..%5c..%5cbackend.json': 404,
      'ocr-backend://local/current_page_image?url=http://example.invalid/': 404,
      'ocr-backend://elsewhere/current_page_image': 404
    });
    expect(statuses['ocr-backend://local/current_page_image?t=1'].cacheControl).toBe('no-store');

    fs.rmSync(holdFile, { force: true });
    expect(await window.evaluate(() => window.__heldOcr.then((result) => result.success))).toBe(true);
    // Once the OCR is done, no page is shown.
    const idle = await electronApp.evaluate(async ({ net }) => (await net.fetch('ocr-backend://local/current_page_image?t=4')).status);
    expect(idle).toBe(404);
  });

  test('untrusted OCR markdown renders without active content', async () => {
    const markdownFile = path.join(profile.root, 'malicious.md');
    fs.writeFileSync(markdownFile, MALICIOUS_MARKDOWN, 'utf-8');
    const figuresDir = path.join(profile.root, 'figures');
    writeFileEnsuringDir(path.join(figuresDir, 'figure 1.png'), PNG_1X1);
    ({ electronApp, window } = await launchApp({
      ...profile,
      env: { MOCK_DOCUMENT_MARKDOWN_FILE: markdownFile, MOCK_DOCUMENT_FIGURES_DIR: figuresDir }
    }));
    await electronApp.evaluate(({ shell }) => {
      global.__openedExternal = [];
      shell.openExternal = async (url) => {
        global.__openedExternal.push(url);
      };
    });

    await chooseFilesInApp(electronApp, window, [fixtures.imagePath]);
    await window.evaluate((imagePath) => window.loadImage(imagePath), fixtures.imagePath);
    await window.locator('#ocr-btn').click();
    await expect(window.locator('#results-content table')).toBeVisible();

    const report = await window.evaluate(() => {
      const root = document.getElementById('results-content');
      const attributes = [...root.querySelectorAll('*')].flatMap((element) => [...element.attributes].map((attribute) => attribute.name));
      return {
        heading: root.querySelector('h1')?.textContent,
        forbidden: [...root.querySelectorAll('script, iframe, frame, object, embed, meta, base, link, style, form, input, button, textarea, select, svg, math, label')]
          .map((element) => element.tagName.toLowerCase()),
        idAttributes: attributes.filter((name) => ['id', 'name', 'for', 'form'].includes(name)),
        ocrButtonIsTheApps: document.getElementById('ocr-btn')?.tagName === 'BUTTON',
        eventAttributes: attributes.filter((name) => name.startsWith('on')),
        targetAttributes: attributes.filter((name) => name === 'target' || name === 'style' || name === 'srcset'),
        hrefs: [...root.querySelectorAll('a')].map((anchor) => anchor.getAttribute('href')),
        imageSources: [...root.querySelectorAll('img')].map((image) => image.getAttribute('src')),
        colspan: root.querySelector('th')?.getAttribute('colspan'),
        rowspan: root.querySelector('td')?.getAttribute('rowspan'),
        pwned: window.__pwned ?? null
      };
    });
    expect(report.heading).toBe('Quarterly report');
    expect(report.forbidden).toEqual([]);
    expect(report.idAttributes).toEqual([]);
    expect(report.ocrButtonIsTheApps).toBe(true);
    expect(report.eventAttributes).toEqual([]);
    expect(report.targetAttributes).toEqual([]);
    expect(report.hrefs.filter((href) => href && /^\s*javascript:/i.test(href))).toEqual([]);
    expect(report.imageSources).toHaveLength(1);
    // The figure in this run's own folder.
    expect(report.imageSources[0]).toMatch(/^ocr-backend:\/\/local\/outputs\/single_\d{8}_\d{6}_\d{3}\/images\/figure%201\.png\?t=\d+$/);
    expect(report.colspan).toBe('2');
    expect(report.rowspan).toBe('2');
    expect(report.pwned).toBeNull();

    // The output image loads through the scheme.
    await expect
      .poll(() => window.evaluate(() => document.querySelector('#results-content img')?.naturalWidth || 0))
      .toBe(1);

    // Links in results neither navigate the window nor open anything.
    const clickPrevented = await window.evaluate(() => {
      const anchor = [...document.querySelectorAll('#results-content a')].find((link) => link.textContent === 'external link');
      const click = new MouseEvent('click', { bubbles: true, cancelable: true });
      anchor.dispatchEvent(click);
      return click.defaultPrevented;
    });
    expect(clickPrevented).toBe(true);
    await new Promise((resolve) => setTimeout(resolve, 500));
    expect(window.url()).toMatch(/index\.html$/);
    expect(await electronApp.evaluate(() => global.__openedExternal)).toEqual([]);
    expect(await window.evaluate(() => window.__pwned ?? null)).toBeNull();
  });
});
