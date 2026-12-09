'use strict';

// The application menu. Electron's default menu offers Reload and Toggle
// Developer Tools in every build and its Help menu links to electronjs.org;
// this one keeps those developer items to unpackaged (development) runs and
// points Help at the project.

const PROJECT_URL = 'https://github.com/jmoore2333/deepseek-ocr-client';
const ISSUES_URL = `${PROJECT_URL}/issues`;

/**
 * Template for Menu.buildFromTemplate().
 *   appName      shown as the macOS app menu title
 *   isPackaged   app.isPackaged: no Reload/DevTools items when true
 *   platform     process.platform
 *   openUrl(url) opens a Help link in the browser
 */
function buildApplicationMenuTemplate({ appName, isPackaged, platform, openUrl }) {
  const isMac = platform === 'darwin';
  const template = [];

  if (isMac) {
    template.push({
      label: appName,
      submenu: [
        { role: 'about' },
        { type: 'separator' },
        { role: 'services' },
        { type: 'separator' },
        { role: 'hide' },
        { role: 'hideOthers' },
        { role: 'unhide' },
        { type: 'separator' },
        { role: 'quit' }
      ]
    });
  }

  template.push({ label: 'File', submenu: [isMac ? { role: 'close' } : { role: 'quit' }] });
  // Keeps the standard clipboard shortcuts working in the window.
  template.push({
    label: 'Edit',
    submenu: [
      { role: 'undo' },
      { role: 'redo' },
      { type: 'separator' },
      { role: 'cut' },
      { role: 'copy' },
      { role: 'paste' },
      { role: 'selectAll' }
    ]
  });

  const viewItems = [];
  if (!isPackaged) {
    viewItems.push({ role: 'reload' }, { role: 'forceReload' }, { role: 'toggleDevTools' }, { type: 'separator' });
  }
  viewItems.push(
    { role: 'resetZoom' },
    { role: 'zoomIn' },
    { role: 'zoomOut' },
    { type: 'separator' },
    { role: 'togglefullscreen' }
  );
  template.push({ label: 'View', submenu: viewItems });
  template.push({ role: 'windowMenu' });
  template.push({
    role: 'help',
    submenu: [
      { label: 'Project Page', click: () => openUrl(PROJECT_URL) },
      { label: 'Report an Issue', click: () => openUrl(ISSUES_URL) }
    ]
  });
  return template;
}

module.exports = {
  ISSUES_URL,
  PROJECT_URL,
  buildApplicationMenuTemplate
};
