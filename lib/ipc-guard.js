'use strict';

// The trust boundary for renderer -> main IPC. Every ipcMain.handle channel is
// registered through createIpcGuard(...).handle(channel, handler), which
//   1. accepts a call only from the main frame of the app window while it
//      shows the app's own index.html (no sub-frame, srcdoc document, other
//      window or page);
//   2. runs the channel's argument check from CHANNEL_RULES: a channel that
//      reads or lists files accepts only paths the user chose in the app;
//   3. after the handler, records what main handed out (CHANNEL_RULES `after`):
//      file and folder dialog results, folder listings, dropped files, the
//      page image of the running queue item (display only, never readable by
//      the OCR channels) and the folders of the last queue run and the last
//      single OCR run, which open-folder opens.
// A channel without a rule cannot be registered, so every new channel has to
// state here what it accepts. Channels that take file system paths MUST check
// them against the approved paths.

const fs = require('fs');
const path = require('path');

const { isAppEntryUrl, isKeyInside, normalizePathKey } = require('./window-security');

const MAX_PATHS_PER_CALL = 10000;
const MAX_PREVIEW_PATHS = 256;
const MAX_QUEUE_ITEM_ID_LENGTH = 200;

const FILE_NOT_CHOSEN_ERROR =
  'This file was not chosen in the app. Select it again with the file picker or drag it onto the window.';
const FOLDER_NOT_CHOSEN_ERROR = 'This folder was not chosen in the app. Select it again with Add Folder.';
const DROPPED_FILE_ERROR = 'Only image and PDF files can be dropped.';
const NO_FILES_ERROR = 'No files to add to the queue.';
const INVALID_QUEUE_ITEM_ERROR = 'Invalid queue item.';
// The folders open-folder can open: main's record of the last run of each kind.
const OPEN_FOLDER_TARGETS = Object.freeze(['queue', 'single']);

function tooManyFilesError(count) {
  return `Too many files at once: ${count} were chosen, but at most ${MAX_PATHS_PER_CALL} can be added in one step. `
    + 'Add them in smaller batches.';
}

function pathApiFor(platform) {
  return platform === 'win32' ? path.win32 : path.posix;
}

function isPlainObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

const accept = (args) => ({ args });
const refuse = (error) => ({ error });

// Per-item queue actions name the item by the backend's id; main looks its
// folder and files up in the backend's own answer (lib/queue-item-results.js).
function validateQueueItemId([itemId]) {
  return Number.isSafeInteger(itemId) && itemId >= 0 ? accept([itemId]) : refuse(INVALID_QUEUE_ITEM_ERROR);
}

// Cleanup requests carry limits and run ids only: folder names that main.js
// matches against the outputs folder itself, never paths it would trust.
function validateRetentionRequest([request]) {
  if (request === undefined || request === null) {
    return accept([request]);
  }
  if (!isPlainObject(request)) {
    return refuse('Invalid cleanup request.');
  }
  const { runIds } = request;
  if (runIds !== undefined && (
    !Array.isArray(runIds) ||
    runIds.length > MAX_PATHS_PER_CALL ||
    !runIds.every((id) => typeof id === 'string' && id.length > 0 && id.length <= 255)
  )) {
    return refuse('Invalid list of runs to delete.');
  }
  return accept([request]);
}

/**
 * Paths the user chose in the app (dialogs, folder listings, drag and drop),
 * which the window may load and the OCR channels may read, plus the page
 * images the backend reports for the running queue item, which the window
 * may only display (the most recent MAX_PREVIEW_PATHS of them).
 */
function createApprovedPaths({ platform = process.platform } = {}) {
  const files = new Set();
  const folders = new Set();
  const previews = new Set();
  const keyOf = (value) => normalizePathKey(value, platform);
  const add = (set, value) => {
    const key = keyOf(value);
    if (key) {
      set.add(key);
    }
    return Boolean(key);
  };
  const has = (set, value) => {
    const key = keyOf(value);
    return Boolean(key) && set.has(key);
  };
  return {
    approveFile: (value) => add(files, value),
    approveFolder: (value) => add(folders, value),
    approvePreview(value) {
      const key = keyOf(value);
      if (!key) {
        return false;
      }
      previews.delete(key);
      previews.add(key);
      while (previews.size > MAX_PREVIEW_PATHS) {
        previews.delete(previews.values().next().value);
      }
      return true;
    },
    isApprovedFile: (value) => has(files, value),
    isApprovedFolder: (value) => has(folders, value),
    // What the window may load as an image: chosen files and queue previews.
    isViewable: (value) => has(files, value) || has(previews, value),
    clear() {
      files.clear();
      folders.clear();
      previews.clear();
    }
  };
}

// Channels that take no paths: arguments, if any, reach the handler unchanged.
const PASS_THROUGH = Object.freeze({});

/**
 * Per-channel policy. validate(args, ctx) returns { args } (what the handler
 * receives) or { error } (the call returns { success: false, error } without
 * running the handler). after(result, args, ctx) runs on the handler's result.
 */
const CHANNEL_RULES = Object.freeze({
  'check-server-status': PASS_THROUGH,
  'get-startup-status': PASS_THROUGH,
  'get-backend-state': PASS_THROUGH,
  'restart-backend': PASS_THROUGH,
  'get-progress': PASS_THROUGH,
  'load-model': PASS_THROUGH,
  'cancel-model-load': PASS_THROUGH,
  'cancel-setup': PASS_THROUGH,
  'get-searchable-pdf-capabilities': PASS_THROUGH,
  'get-model-info': PASS_THROUGH,
  'get-supported-input-types': PASS_THROUGH,
  // The live queue preview shows the page image the backend is working on.
  'get-queue-status': {
    after(result, args, ctx) {
      const imagePath = result && result.success && result.data && result.data.current_file
        ? result.data.current_file.image_path
        : null;
      if (typeof imagePath === 'string' && imagePath) {
        ctx.approvedPaths.approvePreview(imagePath);
      }
    }
  },
  'clear-queue': PASS_THROUGH,
  'pause-queue': PASS_THROUGH,
  'resume-queue': PASS_THROUGH,
  'cancel-queue': PASS_THROUGH,
  'retry-failed-queue': PASS_THROUGH,
  'run-preflight-check': PASS_THROUGH,
  'export-diagnostics': PASS_THROUGH,
  'get-retention-policy': PASS_THROUGH,
  'preview-retention-cleanup': { validate: validateRetentionRequest },
  'apply-retention-cleanup': { validate: validateRetentionRequest },

  'select-image': {
    after(result, args, ctx) {
      if (result && result.success) {
        ctx.approvedPaths.approveFile(result.filePath);
      }
    }
  },
  'select-images': {
    after(result, args, ctx) {
      if (result && result.success && Array.isArray(result.filePaths)) {
        result.filePaths.forEach((filePath) => ctx.approvedPaths.approveFile(filePath));
      }
    }
  },
  'select-folder': {
    after(result, args, ctx) {
      if (result && result.success) {
        ctx.approvedPaths.approveFolder(result.folderPath);
      }
    }
  },
  'list-folder-inputs': {
    validate([folderPath], ctx) {
      return ctx.approvedPaths.isApprovedFolder(folderPath) ? accept([folderPath]) : refuse(FOLDER_NOT_CHOSEN_ERROR);
    },
    // Approve the listed files, but only those that really lie in the folder.
    after(result, [folderPath], ctx) {
      if (!result || !result.success || !Array.isArray(result.filePaths)) {
        return;
      }
      const folderKey = normalizePathKey(folderPath, ctx.platform);
      for (const filePath of result.filePaths) {
        const fileKey = normalizePathKey(filePath, ctx.platform);
        if (fileKey && fileKey !== folderKey && isKeyInside(fileKey, folderKey, ctx.platform)) {
          ctx.approvedPaths.approveFile(filePath);
        }
      }
    }
  },
  // { target: 'queue' | 'single' }: main opens the folder of the last run of
  // that kind as it recorded it itself (or the outputs folder); a path from
  // the renderer is never used.
  'open-folder': {
    validate([payload]) {
      const target = isPlainObject(payload) ? payload.target : null;
      return OPEN_FOLDER_TARGETS.includes(target) ? accept([target]) : refuse('Unknown folder.');
    }
  },
  'open-queue-item-folder': { validate: validateQueueItemId },
  'show-queue-item-result': { validate: validateQueueItemId },
  'copy-queue-item-result': { validate: validateQueueItemId },
  'retry-queue-item': { validate: validateQueueItemId },
  'perform-ocr': {
    validate([payload], ctx) {
      if (!isPlainObject(payload) || !ctx.approvedPaths.isApprovedFile(payload.imagePath)) {
        return refuse(FILE_NOT_CHOSEN_ERROR);
      }
      return accept([payload]);
    },
    // The run's own folder (outputs/single_…), for the document ZIP's figures.
    after(result, args, ctx) {
      if (result && result.success && result.data) {
        ctx.recordSingleRunFolder(result.data.output_dir);
      }
    }
  },
  'add-to-queue': {
    validate([payload], ctx) {
      const filePaths = isPlainObject(payload) ? payload.filePaths : null;
      if (!Array.isArray(filePaths) || filePaths.length === 0) {
        return refuse(NO_FILES_ERROR);
      }
      // main reads every file into memory for one upload, so one call is capped.
      if (filePaths.length > MAX_PATHS_PER_CALL) {
        return refuse(tooManyFilesError(filePaths.length));
      }
      if (!filePaths.every((filePath) => ctx.approvedPaths.isApprovedFile(filePath))) {
        return refuse(FILE_NOT_CHOSEN_ERROR);
      }
      return accept([payload]);
    }
  },
  'process-queue': {
    after(result, args, ctx) {
      if (result && result.success && result.data) {
        ctx.recordQueueFolder(result.data.queue_folder);
      }
    }
  },
  'remove-from-queue': {
    validate([itemId]) {
      const valid = (typeof itemId === 'string' && itemId.length > 0 && itemId.length <= MAX_QUEUE_ITEM_ID_LENGTH)
        || Number.isSafeInteger(itemId);
      return valid ? accept([itemId]) : refuse('Invalid queue item.');
    }
  },
  'save-document-zip': {
    validate([payload]) {
      const valid = isPlainObject(payload) && (payload.markdownText === undefined || typeof payload.markdownText === 'string');
      return valid ? accept([payload]) : refuse('Nothing to save.');
    }
  },
  'save-searchable-pdf': {
    validate([payload], ctx) {
      if (!isPlainObject(payload) || !ctx.approvedPaths.isApprovedFile(payload.sourcePdfPath)) {
        return refuse(FILE_NOT_CHOSEN_ERROR);
      }
      return accept([payload]);
    }
  },
  'update-retention-policy': {
    validate([policy]) {
      return policy === undefined || policy === null || isPlainObject(policy)
        ? accept([policy])
        : refuse('Invalid retention policy.');
    }
  },
  // main.js decides which URLs may open (lib/window-security.js toSafeExternalUrl).
  'open-external': {
    validate([url]) {
      return typeof url === 'string' ? accept([url]) : refuse('Only web links can be opened.');
    }
  },
  // Only preload.js calls this, with the path webUtils.getPathForFile found
  // for a File the user dropped. It must be an existing image or PDF file.
  'approve-dropped-file': {
    validate([filePath], ctx) {
      if (!normalizePathKey(filePath, ctx.platform)) {
        return refuse(DROPPED_FILE_ERROR);
      }
      if (!ctx.inputExtensions.has(pathApiFor(ctx.platform).extname(filePath).toLowerCase())) {
        return refuse(DROPPED_FILE_ERROR);
      }
      try {
        if (!ctx.statSync(filePath).isFile()) {
          return refuse(DROPPED_FILE_ERROR);
        }
      } catch (error) {
        return refuse('The dropped file could not be read.');
      }
      return accept([filePath]);
    },
    after(result, [filePath], ctx) {
      if (result && result.success) {
        ctx.approvedPaths.approveFile(filePath);
      }
    }
  }
});

/**
 * Why `event` does not come from the app document, or null when it does: the
 * sender must be the app window's main frame showing <appRoot>/index.html.
 */
function describeUntrustedSender(event, { trustedWebContents, appRoot, platform = process.platform }) {
  if (!trustedWebContents || trustedWebContents.isDestroyed()) {
    return 'the app window is not open';
  }
  if (!event || event.sender !== trustedWebContents) {
    return 'not sent by the app window';
  }
  let frame;
  let mainFrame;
  try {
    frame = event.senderFrame;
    mainFrame = trustedWebContents.mainFrame;
  } catch (error) {
    return 'the sending frame is gone';
  }
  if (!frame || !mainFrame) {
    return 'the sending frame is gone';
  }
  if (frame.parent || frame.processId !== mainFrame.processId || frame.routingId !== mainFrame.routingId) {
    return 'sent by a sub-frame';
  }
  if (!isAppEntryUrl(frame.url, appRoot, platform)) {
    return 'sent by a page other than the app';
  }
  return null;
}

/**
 * options:
 *   ipcMain                 Electron's ipcMain (or a test double with handle()).
 *   getTrustedWebContents() the app window's webContents, or null.
 *   appRoot                 folder that holds index.html.
 *   getOutputsDir()         <dataRoot>/outputs; queue folders must lie inside.
 *   inputExtensions         file extensions the app accepts ('.png', '.pdf', ...).
 *   platform, statSync, log(level, message)  injectable for tests.
 */
function createIpcGuard({
  ipcMain,
  getTrustedWebContents,
  appRoot,
  getOutputsDir,
  inputExtensions,
  platform = process.platform,
  statSync = fs.statSync,
  log = () => {}
}) {
  const approvedPaths = createApprovedPaths({ platform });
  let recordedQueueFolder = null;
  let recordedSingleRunFolder = null;

  // folder resolved, when it lies inside the outputs folder (not the folder itself); else null.
  function insideOutputs(folder) {
    const folderKey = normalizePathKey(folder, platform);
    const outputsKey = normalizePathKey(getOutputsDir(), platform);
    if (folderKey && outputsKey && folderKey !== outputsKey && isKeyInside(folderKey, outputsKey, platform)) {
      return pathApiFor(platform).resolve(folder);
    }
    return null;
  }

  const context = {
    approvedPaths,
    platform,
    statSync,
    inputExtensions: new Set(inputExtensions.map((extension) => extension.toLowerCase())),
    recordQueueFolder(folder) {
      recordedQueueFolder = insideOutputs(folder) || recordedQueueFolder;
    },
    // Each success replaces the last one: a ZIP never takes figures from an older run.
    recordSingleRunFolder(folder) {
      recordedSingleRunFolder = insideOutputs(folder);
    }
  };

  async function invoke(channel, rule, handler, event, args) {
    const problem = describeUntrustedSender(event, {
      trustedWebContents: getTrustedWebContents(),
      appRoot,
      platform
    });
    if (problem) {
      log('warn', `Refused IPC "${channel}": ${problem}`);
      throw new Error(`IPC "${channel}" refused: ${problem}`);
    }
    let handlerArgs = args;
    if (rule.validate) {
      const verdict = rule.validate(args, context);
      if (verdict.error) {
        log('warn', `Refused IPC "${channel}": invalid arguments (${verdict.error})`);
        return { success: false, error: verdict.error };
      }
      handlerArgs = verdict.args;
    }
    const result = await handler(event, ...handlerArgs);
    if (rule.after) {
      try {
        rule.after(result, handlerArgs, context);
      } catch (error) {
        log('warn', `IPC "${channel}" bookkeeping failed: ${error.message}`);
      }
    }
    return result;
  }

  function handle(channel, handler) {
    if (!Object.prototype.hasOwnProperty.call(CHANNEL_RULES, channel)) {
      throw new Error(`IPC channel "${channel}" has no rule in lib/ipc-guard.js`);
    }
    const rule = CHANNEL_RULES[channel];
    ipcMain.handle(channel, (event, ...args) => invoke(channel, rule, handler, event, args));
  }

  return {
    handle,
    approvedPaths,
    getRecordedQueueFolder: () => recordedQueueFolder,
    getRecordedSingleRunFolder: () => recordedSingleRunFolder,
    // A new app window is a new renderer: forget what the old one was given.
    reset() {
      approvedPaths.clear();
    }
  };
}

module.exports = {
  CHANNEL_RULES,
  FILE_NOT_CHOSEN_ERROR,
  FOLDER_NOT_CHOSEN_ERROR,
  MAX_PATHS_PER_CALL,
  NO_FILES_ERROR,
  createApprovedPaths,
  createIpcGuard,
  describeUntrustedSender
};
