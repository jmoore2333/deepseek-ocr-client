// The app window is a privileged page: it must never navigate, open what OCR
// output links to without the user, serve local files nobody chose, or let
// anything but its own document use IPC. See lib/ipc-guard.js and
// lib/window-security.js.
const fs = require('fs');
const path = require('path');
const { pathToFileURL } = require('url');
const { test, expect } = require('@playwright/test');
const {
  APP_ROOT,
  PNG_1X1,
  chooseFilesInApp,
  createFixtures,
  createIsolatedProfile,
  launchApp,
  removeDirQuietly,
  removeIsolatedProfile
} = require('./helpers');
const { CONTENT_SECURITY_POLICY, isTrustedExternalUrl } = require('../../lib/window-security');
const { ISSUES_URL, PROJECT_URL } = require('../../lib/app-menu');

// Hosts under .invalid never resolve, so nothing can leave the machine even
// if a check failed.
const HOSTILE_LINKS_MARKDOWN = [
  '# Links',
  '',
  '[userinfo link](http://127.0.0.1:5000@example.invalid/)',
  '',
  '[port link](http://127.0.0.1:50001/)',
  '',
  '<a href="smb://example.invalid/share" target="_blank">smb link</a>',
  '',
  '<a href="file:///etc/hosts" target="_blank">file link</a>',
  '',
  '<meta http-equiv="refresh" content="0;url=https://example.invalid/refresh">',
  '',
  '[https link](https://example.invalid/docs?q=1)',
  '',
  '| a | b |',
  '|---|---|',
  '| 1 | 2 |',
  ''
].join('\n');

function settle(ms = 750) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// Replace shell.openExternal, shell.openPath and dialog.showMessageBox in main
// with recorders; showMessageBox answers with the first button.
async function recordShellCalls(electronApp) {
  await electronApp.evaluate(({ dialog, shell }) => {
    global.__shellCalls = { openExternal: [], openPath: [], messageBoxes: [] };
    shell.openExternal = async (url) => {
      global.__shellCalls.openExternal.push(url);
    };
    shell.openPath = async (target) => {
      global.__shellCalls.openPath.push(target);
      return '';
    };
    dialog.showMessageBox = async (...args) => {
      global.__shellCalls.messageBoxes.push(args[args.length - 1].detail || '');
      return { response: 0, checkboxChecked: false };
    };
  });
}

function shellCalls(electronApp) {
  return electronApp.evaluate(() => global.__shellCalls);
}

test.describe('Window security', () => {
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

  test('links in OCR results never navigate the window; a clicked https link goes to the browser', async () => {
    const markdownFile = path.join(profile.root, 'links.md');
    fs.writeFileSync(markdownFile, HOSTILE_LINKS_MARKDOWN, 'utf-8');
    ({ electronApp, window } = await launchApp({ ...profile, env: { MOCK_DOCUMENT_MARKDOWN_FILE: markdownFile } }));
    await recordShellCalls(electronApp);
    const appUrl = window.url();

    await chooseFilesInApp(electronApp, window, [fixtures.imagePath]);
    await window.evaluate((imagePath) => window.loadImage(imagePath), fixtures.imagePath);
    await window.locator('#ocr-btn').click();
    // Rendered in the sandboxed renderer, tables included.
    await expect(window.locator('#results-content table td').first()).toHaveText('1');

    for (const text of ['userinfo link', 'port link', 'smb link', 'file link']) {
      await window.locator('#results-content a', { hasText: text }).click();
    }
    await settle();
    expect(window.url()).toBe(appUrl);
    expect(electronApp.windows()).toHaveLength(1);
    expect((await shellCalls(electronApp)).openExternal).toEqual([]);

    // A real click on an https link asks first (unknown site), then opens it.
    await window.locator('#results-content a', { hasText: 'https link' }).click();
    await expect.poll(async () => (await shellCalls(electronApp)).openExternal).toEqual(['https://example.invalid/docs?q=1']);
    expect((await shellCalls(electronApp)).messageBoxes).toEqual(['https://example.invalid/docs?q=1']);
    expect(window.url()).toBe(appUrl);
  });

  test('the header links and the Help menu open in the browser', async () => {
    ({ electronApp, window } = await launchApp(profile));
    await recordShellCalls(electronApp);
    const appUrl = window.url();

    // The header links are hidden in windows less than 941px tall.
    await window.setViewportSize({ width: 1400, height: 1100 });
    const links = window.locator('.header-links a');
    await expect(links.first()).toBeVisible();
    const hrefs = await links.evaluateAll((anchors) => anchors.map((anchor) => anchor.href));
    expect(hrefs.length).toBeGreaterThan(0);
    for (const [index, href] of hrefs.entries()) {
      await links.nth(index).click();
      await expect.poll(async () => (await shellCalls(electronApp)).openExternal.length, href).toBe(index + 1);
    }
    await links.first().click({ button: 'middle' });
    const opened = [...hrefs, hrefs[0]];
    await expect.poll(async () => (await shellCalls(electronApp)).openExternal).toEqual(opened);
    // Only links to sites other than the project's own asked first.
    expect((await shellCalls(electronApp)).messageBoxes).toEqual(hrefs.filter((href) => !isTrustedExternalUrl(href)));
    expect(window.url()).toBe(appUrl);
    expect(electronApp.windows()).toHaveLength(1);

    await electronApp.evaluate(({ Menu }) => {
      const help = Menu.getApplicationMenu().items.find((item) => item.role === 'help');
      help.submenu.items.forEach((item) => item.click());
    });
    await expect.poll(async () => (await shellCalls(electronApp)).openExternal).toEqual([...opened, PROJECT_URL, ISSUES_URL]);
  });

  test('main blocks navigation, new windows and unsafe links even when markup gets past the renderer', async () => {
    ({ electronApp, window } = await launchApp(profile));
    await recordShellCalls(electronApp);
    const appUrl = window.url();

    // Markup that DOMPurify would have removed, injected directly, outside the
    // results panel. The preload handles every link click in the document:
    // only https links reach main, which refuses one with a user name and
    // asks before opening an unknown site.
    const linkIds = ['raw-smb', 'raw-https-blank', 'raw-file', 'raw-userinfo', 'raw-https-userinfo'];
    await window.evaluate(() => {
      const bar = document.createElement('div');
      bar.style.cssText = 'position: fixed; top: 0; left: 0; z-index: 2147483647; background: #fff; padding: 8px;';
      bar.innerHTML = [
        '<a id="raw-smb" href="smb://example.invalid/share" target="_blank">raw smb</a> ',
        '<a id="raw-https-blank" href="https://example.invalid/blank" target="_blank">raw https blank</a> ',
        '<a id="raw-file" href="file:///etc/hosts">raw file</a> ',
        '<a id="raw-userinfo" href="http://127.0.0.1:5000@example.invalid/">raw userinfo</a> ',
        '<a id="raw-https-userinfo" href="https://github.com@example.invalid/" target="_blank">raw https userinfo</a>'
      ].join('');
      document.body.appendChild(bar);
    });
    // Real (trusted) mouse clicks at each link's position.
    const boxes = [];
    for (const id of linkIds) {
      boxes.push(await window.locator(`#${id}`).boundingBox());
    }
    for (const box of boxes) {
      await window.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
      await settle(250);
    }
    await window.evaluate(() => {
      const meta = document.createElement('meta');
      meta.httpEquiv = 'refresh';
      meta.content = '0;url=https://example.invalid/refresh';
      document.head.appendChild(meta);
      window.open('https://example.invalid/popup');
      window.open('smb://example.invalid/share');
    });
    await settle(1500);
    expect(window.url()).toBe(appUrl);
    expect(electronApp.windows()).toHaveLength(1);
    // The clicked https link (after the question); nothing from the scripts.
    expect(await shellCalls(electronApp)).toMatchObject({
      openExternal: ['https://example.invalid/blank'],
      messageBoxes: ['https://example.invalid/blank']
    });

    // Scripted navigation is stopped as well.
    await window.evaluate(() => {
      window.location.href = 'http://127.0.0.1:5000@example.invalid/';
    });
    await settle();
    expect(window.url()).toBe(appUrl);

    // openExternal accepts only plain https URLs.
    const refused = await window.evaluate(async () => Promise.all([
      'smb://example.invalid/share',
      'file:///etc/hosts',
      'http://example.invalid/',
      'https://user:secret@example.invalid/',
      'https://github.com@example.invalid/',
      'javascript:alert(1)',
      'https://exa\nmple.invalid/'
    ].map((url) => window.appAPI.openExternal(url))));
    expect(refused.every((result) => result.success === false)).toBe(true);
    expect((await shellCalls(electronApp)).openExternal).toEqual(['https://example.invalid/blank']);

    // The project's own site opens without a question.
    const trusted = await window.evaluate(() => window.appAPI.openExternal('https://github.com/jmoore2333/deepseek-ocr-client'));
    expect(trusted.success).toBe(true);
    expect(await shellCalls(electronApp)).toMatchObject({
      openExternal: ['https://example.invalid/blank', 'https://github.com/jmoore2333/deepseek-ocr-client'],
      messageBoxes: ['https://example.invalid/blank']
    });
  });

  test('only files chosen in the app can be read, listed, exported or opened', async () => {
    ({ electronApp, window } = await launchApp(profile));
    await recordShellCalls(electronApp);
    const outsideDir = path.join(profile.root, 'not-chosen');
    fs.mkdirSync(outsideDir);
    const outsideImage = path.join(outsideDir, 'secret.png');
    fs.writeFileSync(outsideImage, PNG_1X1);

    const ocrPayload = { promptType: 'document', baseSize: 1024, imageSize: 640, cropMode: false };
    const refused = await window.evaluate(async ({ imagePath, pdfPath, folder, payload }) => ({
      ocr: await window.appAPI.performOCR({ ...payload, imagePath }),
      queue: await window.appAPI.addToQueue({ ...payload, filePaths: [imagePath] }),
      list: await window.appAPI.listFolderInputs(folder),
      pdf: await window.appAPI.saveSearchablePdf({ sourcePdfPath: pdfPath })
    }), { imagePath: fixtures.imagePath, pdfPath: fixtures.pdfPath, folder: outsideDir, payload: ocrPayload });
    for (const result of Object.values(refused)) {
      expect(result.success).toBe(false);
      expect(result.error).toMatch(/not chosen in the app/);
    }

    // The window cannot load an unchosen local file either, only a chosen one.
    const loadSource = (source) => window.evaluate((src) => new Promise((resolve) => {
      const image = new Image();
      image.onload = () => resolve('loaded');
      image.onerror = () => resolve('blocked');
      image.src = src;
    }), source);
    const loadImage = (filePath) => loadSource(pathToFileURL(filePath).href);
    expect(await loadImage(fixtures.imagePath)).toBe('blocked');

    await chooseFilesInApp(electronApp, window, [fixtures.imagePath]);
    expect(await loadImage(fixtures.imagePath)).toBe('loaded');
    expect(await loadImage(outsideImage)).toBe('blocked');

    // A '%' in the path that starts no %XX escape is a literal '%', as in
    // Chromium's own file loader: such a chosen file previews whether the
    // window asks for its raw path (as renderer.js does) or a file URL.
    const percentDir = path.join(profile.root, '50% off');
    fs.mkdirSync(percentDir);
    const percentImage = path.join(percentDir, 'Invoice 100% paid.png');
    fs.writeFileSync(percentImage, PNG_1X1);
    expect(await loadSource(percentImage)).toBe('blocked');
    await chooseFilesInApp(electronApp, window, [percentImage]);
    expect(await loadSource(percentImage)).toBe('loaded');
    expect(await loadImage(percentImage)).toBe('loaded');
    const ocr = await window.evaluate((payload) => window.appAPI.performOCR(payload), { ...ocrPayload, imagePath: fixtures.imagePath });
    expect(ocr.success).toBe(true);
    // Choosing one file does not approve its neighbours.
    const neighbour = await window.evaluate((payload) => window.appAPI.performOCR(payload), { ...ocrPayload, imagePath: fixtures.pdfPath });
    expect(neighbour.success).toBe(false);

    // A chosen folder can be listed, and only its files become usable.
    await electronApp.evaluate(({ dialog }, folder) => {
      dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [folder] });
    }, fixtures.dir);
    const listed = await window.evaluate(async () => {
      const folder = await window.appAPI.selectFolder();
      return window.appAPI.listFolderInputs(folder.folderPath);
    });
    expect(listed.success).toBe(true);
    expect(listed.filePaths.sort()).toEqual([fixtures.pdfPath, fixtures.imagePath].sort());
    const queued = await window.evaluate((payload) => window.appAPI.addToQueue(payload), { ...ocrPayload, filePaths: listed.filePaths });
    expect(queued.success).toBe(true);
    const mixed = await window.evaluate((payload) => window.appAPI.addToQueue(payload), { ...ocrPayload, filePaths: [fixtures.imagePath, outsideImage] });
    expect(mixed.success).toBe(false);

    // open-folder ignores its argument: before any run it opens the outputs folder ...
    const outputsDir = path.join(profile.dataDir, 'outputs');
    await window.evaluate(() => window.appAPI.openFolder('/'));
    // ... afterwards the run folder main recorded from the backend's answer.
    const run = await window.evaluate(() => window.appAPI.processQueue());
    expect(run.success).toBe(true);
    fs.mkdirSync(run.data.queue_folder, { recursive: true });
    await window.evaluate((folder) => window.appAPI.openFolder(folder), outsideDir);
    expect((await shellCalls(electronApp)).openPath).toEqual([outputsDir, run.data.queue_folder]);
  });

  test('a dropped file is resolved through webUtils and approved; a made-up File is not', async () => {
    ({ electronApp, window } = await launchApp(profile));

    // Playwright cannot drag from the OS, so a real file comes in through a
    // file input and is dropped with a DataTransfer.
    await window.evaluate(() => {
      const input = document.createElement('input');
      input.type = 'file';
      input.id = 'e2e-file-input';
      input.hidden = true;
      document.body.appendChild(input);
    });
    await window.locator('#e2e-file-input').setInputFiles(fixtures.imagePath);
    await window.evaluate(() => {
      const dataTransfer = new DataTransfer();
      dataTransfer.items.add(document.getElementById('e2e-file-input').files[0]);
      document.getElementById('drop-zone').dispatchEvent(new DragEvent('drop', { dataTransfer, bubbles: true, cancelable: true }));
    });
    // The preview loads (the window may show the dropped file) and OCR runs.
    await expect.poll(() => window.evaluate(() => document.getElementById('image-preview').naturalWidth)).toBe(1);
    expect(await window.locator('#selected-file-label').textContent()).toBe('sample.png');
    await window.locator('#ocr-btn').click();
    await expect(window.locator('#copy-btn')).toBeVisible();
    await expect(window.locator('#results-content')).toContainText('Mock');

    // A File built in the page has no path and is never approved.
    const madeUp = await window.evaluate(async () => {
      const file = new File(['not a file'], 'invented.png', { type: 'image/png' });
      const direct = await window.appAPI.getPathForFile(file);
      const dataTransfer = new DataTransfer();
      dataTransfer.items.add(file);
      document.getElementById('clear-btn').click();
      document.getElementById('drop-zone').dispatchEvent(new DragEvent('drop', { dataTransfer, bubbles: true, cancelable: true }));
      return direct;
    });
    expect(madeUp).toBeNull();
    await expect(window.locator('#message-banner')).toContainText('could not be opened');
  });

  test('IPC is refused from other pages and sub-frames', async () => {
    ({ electronApp, window } = await launchApp(profile));

    // The app document itself is served.
    expect((await window.evaluate(() => window.appAPI.getProgress())).status).toBe('idle');

    const outcome = await electronApp.evaluate(async ({ BrowserWindow }, preload) => {
      const probe = new BrowserWindow({
        show: false,
        webPreferences: { preload, sandbox: true, contextIsolation: true, nodeIntegrationInSubFrames: true }
      });
      // The app stops every frame navigation; lift that for this window so a
      // sub-frame with the preload exists and the IPC check is tested alone.
      probe.webContents.removeAllListeners('will-frame-navigate');
      const call = 'window.appAPI.getProgress().then(() => "accepted", (error) => "refused: " + error.message)';
      try {
        await probe.loadURL(`data:text/html,${encodeURIComponent('<p>probe</p><iframe srcdoc="<p>frame</p>"></iframe>')}`);
        const frame = probe.webContents.mainFrame.frames[0];
        return {
          page: await probe.webContents.executeJavaScript(call),
          frameHasApi: await frame.executeJavaScript('typeof window.appAPI'),
          frame: await frame.executeJavaScript(call)
        };
      } finally {
        probe.destroy();
      }
    }, path.join(APP_ROOT, 'preload.js'));
    // Both the probe page and its sub-frame are refused for being in another
    // window; the sub-frame rule is checked in the app window below.
    expect(outcome.page).toMatch(/^refused: .*not sent by the app window/);
    expect(outcome.frameHasApi).toBe('object');
    expect(outcome.frame).toMatch(/^refused: .*not sent by the app window/);

    // A srcdoc frame in the app window gets no preload (no appAPI of its own)
    // and inherits the CSP, so its inline script cannot reach the parent's.
    const srcdoc = await window.evaluate(async () => {
      const frame = document.createElement('iframe');
      frame.srcdoc = '<p>inside</p><script>parent.__fromFrame = typeof parent.appAPI;</scr' + 'ipt>';
      await new Promise((resolve) => {
        frame.onload = resolve;
        document.body.appendChild(frame);
      });
      return {
        frameApi: typeof frame.contentWindow.appAPI,
        fromFrame: window.__fromFrame ?? null
      };
    });
    expect(srcdoc).toEqual({ frameApi: 'undefined', fromFrame: null });

    // So a sub-frame of the app window cannot send IPC at all. Should one
    // ever get the preload, the guard still refuses it: the registered
    // get-progress handler is called as Electron would call it for that
    // frame, i.e. with the app window as sender and the frame as senderFrame.
    // (Electron keeps ipcMain.handle() handlers in ipcMain._invokeHandlers.)
    const verdicts = await electronApp.evaluate(async ({ BrowserWindow, ipcMain }) => {
      const contents = BrowserWindow.getAllWindows()[0].webContents;
      const handler = ipcMain._invokeHandlers && ipcMain._invokeHandlers.get('get-progress');
      if (typeof handler !== 'function') {
        return { error: 'ipcMain._invokeHandlers has no get-progress handler' };
      }
      const callFrom = (senderFrame) => Promise.resolve(handler({ sender: contents, senderFrame }))
        .then((result) => `accepted: ${result.status}`, (error) => `refused: ${error.message}`);
      const subFrame = contents.mainFrame.frames[0];
      return {
        frames: contents.mainFrame.frames.length,
        subFrameHasParent: Boolean(subFrame && subFrame.parent),
        mainFrame: await callFrom(contents.mainFrame),
        subFrame: await callFrom(subFrame)
      };
    });
    expect(verdicts).toMatchObject({ frames: 1, subFrameHasParent: true, mainFrame: 'accepted: idle' });
    expect(verdicts.subFrame).toMatch(/^refused: .*sent by a sub-frame/);
  });

  test('the app document carries a strict CSP and the window serves only its own files', async () => {
    ({ electronApp, window } = await launchApp(profile));
    const evilScript = path.join(profile.root, 'evil.js');
    fs.writeFileSync(evilScript, 'window.__evil = true; try { parent.__evilParent = true; } catch (error) {}', 'utf-8');

    const responses = await electronApp.evaluate(async ({ net }, urls) => {
      const results = {};
      for (const [name, url] of Object.entries(urls)) {
        const response = await net.fetch(url);
        results[name] = { status: response.status, csp: response.headers.get('content-security-policy') };
      }
      return results;
    }, {
      index: pathToFileURL(path.join(APP_ROOT, 'index.html')).href,
      renderer: pathToFileURL(path.join(APP_ROOT, 'renderer.js')).href,
      vendor: pathToFileURL(path.join(APP_ROOT, 'vendor', 'purify.min.js')).href,
      main: pathToFileURL(path.join(APP_ROOT, 'main.js')).href,
      packageJson: pathToFileURL(path.join(APP_ROOT, 'package.json')).href,
      lib: pathToFileURL(path.join(APP_ROOT, 'lib', 'ipc-guard.js')).href,
      evil: pathToFileURL(evilScript).href
    });
    expect(responses.index).toEqual({ status: 200, csp: CONTENT_SECURITY_POLICY });
    expect(responses.renderer.status).toBe(200);
    expect(responses.vendor.status).toBe(200);
    for (const name of ['main', 'packageJson', 'lib', 'evil']) {
      expect(responses[name].status).toBe(404);
    }

    // A script from another folder never runs, directly or in a srcdoc frame,
    // and inline script is refused by the CSP.
    const result = await window.evaluate(async (src) => {
      const script = document.createElement('script');
      script.src = src;
      const direct = await new Promise((resolve) => {
        script.onload = () => resolve('loaded');
        script.onerror = () => resolve('blocked');
        document.body.appendChild(script);
      });
      const frame = document.createElement('iframe');
      frame.srcdoc = `<script src="${src}"></scr` + 'ipt>';
      document.body.appendChild(frame);
      const inline = document.createElement('script');
      inline.textContent = 'window.__inline = true;';
      document.body.appendChild(inline);
      await new Promise((resolve) => setTimeout(resolve, 750));
      return { direct, evil: window.__evil ?? null, evilParent: window.__evilParent ?? null, inline: window.__inline ?? null };
    }, pathToFileURL(evilScript).href);
    expect(result).toEqual({ direct: 'blocked', evil: null, evilParent: null, inline: null });
  });

  test('the renderer is sandboxed without Node and gets no permissions beyond clipboard writes', async () => {
    ({ electronApp, window } = await launchApp(profile));

    const surface = await window.evaluate(() => ({
      require: typeof window.require,
      process: typeof window.process,
      buffer: typeof window.Buffer,
      module: typeof window.module
    }));
    expect(surface).toEqual({ require: 'undefined', process: 'undefined', buffer: 'undefined', module: 'undefined' });

    const settings = await electronApp.evaluate(({ BrowserWindow, Menu, session }) => {
      const preferences = BrowserWindow.getAllWindows()[0].webContents.getLastWebPreferences();
      const menu = Menu.getApplicationMenu();
      const help = menu.items.find((item) => item.role === 'help');
      return {
        sandbox: preferences.sandbox,
        contextIsolation: preferences.contextIsolation,
        nodeIntegration: preferences.nodeIntegration,
        webSecurity: preferences.webSecurity,
        spellCheckerEnabled: session.defaultSession.isSpellCheckerEnabled(),
        spellCheckerLanguages: session.defaultSession.getSpellCheckerLanguages(),
        helpItems: help.submenu.items.map((item) => item.label)
      };
    });
    expect(settings).toMatchObject({
      sandbox: true,
      contextIsolation: true,
      nodeIntegration: false,
      webSecurity: true,
      spellCheckerEnabled: false,
      helpItems: ['Project Page', 'Report an Issue']
    });
    if (process.platform !== 'darwin') {
      // macOS uses the system spellchecker; elsewhere no dictionary is chosen,
      // so none is downloaded.
      expect(settings.spellCheckerLanguages).toEqual([]);
    }
    // No dictionary is downloaded. On Linux Chromium creates an empty
    // Dictionaries folder whenever it looks up its path; files in it would be
    // a download.
    const filesIn = (folder) => (fs.existsSync(folder)
      ? fs.readdirSync(folder, { recursive: true }).map(String)
      : []);
    expect(filesIn(path.join(profile.userDataDir, 'electron-session', 'Dictionaries'))).toEqual([]);
    expect(filesIn(path.join(profile.userDataDir, 'Dictionaries'))).toEqual([]);

    const permissions = await window.evaluate(async () => {
      const states = {};
      for (const name of ['clipboard-write', 'clipboard-read', 'geolocation', 'notifications', 'camera', 'microphone']) {
        try {
          states[name] = (await navigator.permissions.query({ name })).state;
        } catch (error) {
          states[name] = `error: ${error.message}`;
        }
      }
      return states;
    });
    expect(permissions).toEqual({
      'clipboard-write': 'granted',
      'clipboard-read': 'denied',
      geolocation: 'denied',
      notifications: 'denied',
      camera: 'denied',
      microphone: 'denied'
    });
  });
});
