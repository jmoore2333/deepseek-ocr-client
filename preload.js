// Only 'electron' may be required here, so the preload also runs in a sandboxed renderer.
const { contextBridge, ipcRenderer, webUtils } = require('electron');

function subscribe(channel, callback) {
  if (typeof callback !== 'function') {
    return () => {};
  }
  const listener = (_event, payload) => callback(payload);
  ipcRenderer.on(channel, listener);
  return () => ipcRenderer.removeListener(channel, listener);
}

contextBridge.exposeInMainWorld('appAPI', {
  onStartupStatus: (callback) => subscribe('startup-status', callback),
  getStartupStatus: () => ipcRenderer.invoke('get-startup-status'),

  // Backend lifecycle: { state: 'starting'|'ready'|'exited'|'restarting'|'error', message, code, stderrTail }
  onBackendState: (callback) => subscribe('backend-state', callback),
  getBackendState: () => ipcRenderer.invoke('get-backend-state'),
  restartBackend: () => ipcRenderer.invoke('restart-backend'),

  checkServerStatus: () => ipcRenderer.invoke('check-server-status'),
  getProgress: () => ipcRenderer.invoke('get-progress'),
  loadModel: () => ipcRenderer.invoke('load-model'),
  getModelInfo: () => ipcRenderer.invoke('get-model-info'),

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
  // Opens the last queue run's folder (or the outputs folder); main decides which.
  openFolder: () => ipcRenderer.invoke('open-folder'),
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

  runPreflightCheck: () => ipcRenderer.invoke('run-preflight-check'),
  exportDiagnostics: () => ipcRenderer.invoke('export-diagnostics'),
  saveDocumentZip: (markdownText) => ipcRenderer.invoke('save-document-zip', { markdownText }),
  saveSearchablePdf: (payload) => ipcRenderer.invoke('save-searchable-pdf', payload),

  getRetentionPolicy: () => ipcRenderer.invoke('get-retention-policy'),
  updateRetentionPolicy: (policy) => ipcRenderer.invoke('update-retention-policy', policy),
  applyRetentionCleanup: () => ipcRenderer.invoke('apply-retention-cleanup')
});
