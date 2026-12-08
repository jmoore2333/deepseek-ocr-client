// Only 'electron' may be required here, so the preload also runs in a sandboxed renderer.
const { contextBridge, ipcRenderer, webUtils } = require('electron');

// Links never navigate the app window; one reaches the browser only through
// a real click. This covers every link in the app document (the header links,
// links in OCR results, anything added later) and runs before the page's own
// handlers: the link's default action (navigate, or open a window for
// target=_blank) is cancelled, and a trusted left click, or middle click, on
// an https link asks main to open it. Main re-checks the URL and asks before
// opening a site other than the project's own (openExternalSafe), and it
// blocks every navigation and new window on its own as well.
function routeLinkActivation(event) {
  const target = event.target;
  const link = target && typeof target.closest === 'function' ? target.closest('a[href], area[href]') : null;
  if (!link) {
    return;
  }
  event.preventDefault();
  const isOpenClick = event.isTrusted && event.button === (event.type === 'auxclick' ? 1 : 0);
  const href = typeof link.href === 'string' ? link.href : '';
  if (isOpenClick && /^https:/i.test(href)) {
    ipcRenderer.invoke('open-external', href).catch(() => {});
  }
}
window.addEventListener('click', routeLinkActivation, true);
window.addEventListener('auxclick', routeLinkActivation, true);

function subscribe(channel, callback) {
  if (typeof callback !== 'function') {
    return () => {};
  }
  const listener = (_event, payload) => callback(payload);
  ipcRenderer.on(channel, listener);
  return () => ipcRenderer.removeListener(channel, listener);
}

contextBridge.exposeInMainWorld('appAPI', {
  // 'darwin', 'win32' or 'linux': names the file manager in button labels.
  platform: process.platform,

  onStartupStatus: (callback) => subscribe('startup-status', callback),
  getStartupStatus: () => ipcRenderer.invoke('get-startup-status'),

  // Backend lifecycle: { state: 'starting'|'ready'|'exited'|'restarting'|'error', message, code, hint, stderrTail }
  onBackendState: (callback) => subscribe('backend-state', callback),
  getBackendState: () => ipcRenderer.invoke('get-backend-state'),
  restartBackend: () => ipcRenderer.invoke('restart-backend'),
  cancelSetup: () => ipcRenderer.invoke('cancel-setup'),

  checkServerStatus: () => ipcRenderer.invoke('check-server-status'),
  getProgress: () => ipcRenderer.invoke('get-progress'),
  loadModel: () => ipcRenderer.invoke('load-model'),
  cancelModelLoad: () => ipcRenderer.invoke('cancel-model-load'),
  getModelInfo: () => ipcRenderer.invoke('get-model-info'),

  // { success, extensions: ['.jpg', ...] }: the one list of input types (lib/input-types.js).
  getSupportedInputTypes: () => ipcRenderer.invoke('get-supported-input-types'),
  selectImage: () => ipcRenderer.invoke('select-image'),
  selectImages: () => ipcRenderer.invoke('select-images'),
  selectFolder: () => ipcRenderer.invoke('select-folder'),
  // Path of a File the user dropped (File.path no longer exists), approved in
  // main for OCR like a file chosen in the dialog. null for a File that does
  // not come from the file system or is not an image or PDF.
  getPathForFile: async (file) => {
    let filePath = '';
    try {
      filePath = webUtils.getPathForFile(file);
    } catch (error) {
      return null;
    }
    if (!filePath) {
      return null;
    }
    const result = await ipcRenderer.invoke('approve-dropped-file', filePath);
    return result && result.success ? result.filePath : null;
  },
  listFolderInputs: (folderPath) => ipcRenderer.invoke('list-folder-inputs', folderPath),
  // Opens the folder of the last 'queue' run (the default) or 'single' OCR run,
  // or the outputs folder; main decides which folder that is.
  openFolder: (target) => ipcRenderer.invoke('open-folder', { target: target === 'single' ? 'single' : 'queue' }),
  // https links only; other sites ask the user first.
  openExternal: (url) => ipcRenderer.invoke('open-external', url),

  performOCR: (payload) => ipcRenderer.invoke('perform-ocr', payload),

  addToQueue: (payload) => ipcRenderer.invoke('add-to-queue', payload),
  getQueueStatus: () => ipcRenderer.invoke('get-queue-status'),
  processQueue: () => ipcRenderer.invoke('process-queue'),
  clearQueue: () => ipcRenderer.invoke('clear-queue'),
  removeFromQueue: (itemId) => ipcRenderer.invoke('remove-from-queue', itemId),
  pauseQueue: () => ipcRenderer.invoke('pause-queue'),
  resumeQueue: () => ipcRenderer.invoke('resume-queue'),
  cancelQueue: () => ipcRenderer.invoke('cancel-queue'),
  retryFailedQueue: () => ipcRenderer.invoke('retry-failed-queue'),
  // Per-item actions by the backend's item id; main finds the item's folder and files.
  retryQueueItem: (itemId) => ipcRenderer.invoke('retry-queue-item', itemId),
  openQueueItemFolder: (itemId) => ipcRenderer.invoke('open-queue-item-folder', itemId),
  showQueueItemResult: (itemId) => ipcRenderer.invoke('show-queue-item-result', itemId),
  copyQueueItemResult: (itemId) => ipcRenderer.invoke('copy-queue-item-result', itemId),

  runPreflightCheck: () => ipcRenderer.invoke('run-preflight-check'),
  exportDiagnostics: () => ipcRenderer.invoke('export-diagnostics'),
  saveDocumentZip: (markdownText) => ipcRenderer.invoke('save-document-zip', { markdownText }),
  saveSearchablePdf: (payload) => ipcRenderer.invoke('save-searchable-pdf', payload),
  getSearchablePdfCapabilities: () => ipcRenderer.invoke('get-searchable-pdf-capabilities'),

  getRetentionPolicy: () => ipcRenderer.invoke('get-retention-policy'),
  updateRetentionPolicy: (policy) => ipcRenderer.invoke('update-retention-policy', policy),
  applyRetentionCleanup: (request) => ipcRenderer.invoke('apply-retention-cleanup', request),
  previewRetentionCleanup: (criteria) => ipcRenderer.invoke('preview-retention-cleanup', criteria)
});
