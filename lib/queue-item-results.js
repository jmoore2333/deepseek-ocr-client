'use strict';

// Where a queue item's results are, resolved in main from the backend's own
// /queue/status answer by item id; a path from the renderer is never used.
// The item's folder must be a real folder (not a link) inside
// <dataRoot>/outputs, also after links in its parents are resolved, and its
// result file a regular file in that folder that the backend named.

const fs = require('fs');
const path = require('path');

const { isKeyInside, normalizePathKey } = require('./window-security');

// The OCR text of an item: result.mmd for the document prompt, else result.txt.
const RESULT_TEXT_FILES = Object.freeze(['result.mmd', 'result.txt']);

const ITEM_GONE_ERROR = 'This item is no longer in the queue.';
const NO_RESULTS_ERROR = 'This item has no saved results yet.';
const FOLDER_GONE_ERROR = 'The results folder of this item was moved or deleted.';
const FILE_GONE_ERROR = 'The result file of this item was moved or deleted.';

function pathApiFor(platform) {
  return platform === 'win32' ? path.win32 : path.posix;
}

/** The item with this id in a /queue/status body, or null. */
function findQueueItem(status, itemId) {
  const items = status && Array.isArray(status.items) ? status.items : [];
  return items.find((item) => item && typeof item === 'object' && item.id === itemId) || null;
}

/** True when `child` lies strictly inside `parent` (both paths, compared as normalized keys). */
function isStrictlyInside(child, parent, platform) {
  const childKey = normalizePathKey(child, platform);
  const parentKey = normalizePathKey(parent, platform);
  return Boolean(childKey && parentKey && childKey !== parentKey && isKeyInside(childKey, parentKey, platform));
}

function lstatOrNull(fsApi, target) {
  try {
    return fsApi.lstatSync(target);
  } catch (error) {
    return null;
  }
}

/**
 * The item's results: { folder } or, with needFile, { folder, file } (the
 * result text file); else { error, errorCode } with a sentence for the user.
 * errorCode: 'not_found' (no such item), 'no_results' (nothing saved yet),
 * 'folder_missing' or 'file_missing'.
 */
function resolveQueueItemResult(item, { outputsDir, needFile = false, platform = process.platform, fsApi = fs }) {
  if (!item) {
    return { error: ITEM_GONE_ERROR, errorCode: 'not_found' };
  }
  const outputDir = item.output_dir;
  if (typeof outputDir !== 'string' || !outputDir) {
    return { error: NO_RESULTS_ERROR, errorCode: 'no_results' };
  }
  if (!isStrictlyInside(outputDir, outputsDir, platform)) {
    return { error: FOLDER_GONE_ERROR, errorCode: 'folder_missing' };
  }
  const folderStats = lstatOrNull(fsApi, outputDir);
  if (!folderStats || folderStats.isSymbolicLink() || !folderStats.isDirectory()) {
    return { error: FOLDER_GONE_ERROR, errorCode: 'folder_missing' };
  }
  // A parent folder replaced by a link would lead out of the outputs folder.
  let folder;
  try {
    folder = fsApi.realpathSync(outputDir);
    if (!isStrictlyInside(folder, fsApi.realpathSync(outputsDir), platform)) {
      return { error: FOLDER_GONE_ERROR, errorCode: 'folder_missing' };
    }
  } catch (error) {
    return { error: FOLDER_GONE_ERROR, errorCode: 'folder_missing' };
  }
  if (!needFile) {
    return { folder };
  }
  const named = Array.isArray(item.result_files) ? item.result_files : [];
  const name = RESULT_TEXT_FILES.find((candidate) => named.includes(candidate));
  if (!name) {
    return { error: NO_RESULTS_ERROR, errorCode: 'no_results' };
  }
  const file = pathApiFor(platform).join(folder, name);
  const fileStats = lstatOrNull(fsApi, file);
  if (!fileStats || fileStats.isSymbolicLink() || !fileStats.isFile()) {
    return { error: FILE_GONE_ERROR, errorCode: 'file_missing' };
  }
  return { folder, file };
}

module.exports = {
  RESULT_TEXT_FILES,
  findQueueItem,
  resolveQueueItemResult
};
