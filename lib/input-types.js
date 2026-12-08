'use strict';

// The one list of file types the app takes as OCR input. The open dialogs,
// Add Folder, the IPC guard (picked and dropped files) and the renderer (drop
// checks and messages, through get-supported-input-types) all use it.
// The backend accepts the same types (backend/ocr_inputs.py).

const path = require('path');

const INPUT_MIME_TYPES = Object.freeze({
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.gif': 'image/gif',
  '.bmp': 'image/bmp',
  '.webp': 'image/webp',
  '.pdf': 'application/pdf'
});

/** Lower-case extensions with the dot: '.jpg', ..., '.pdf'. */
const INPUT_EXTENSIONS = Object.freeze(Object.keys(INPUT_MIME_TYPES));

const DIALOG_FILTER_NAME = 'Images and PDFs';

function getInputMimeType(filePath) {
  const extension = path.extname(String(filePath || '')).toLowerCase();
  return Object.prototype.hasOwnProperty.call(INPUT_MIME_TYPES, extension)
    ? INPUT_MIME_TYPES[extension]
    : 'application/octet-stream';
}

/** Filters for dialog.showOpenDialog (extensions without the dot). */
function getInputDialogFilters() {
  return [{ name: DIALOG_FILTER_NAME, extensions: INPUT_EXTENSIONS.map((extension) => extension.slice(1)) }];
}

/** What get-supported-input-types answers: { extensions: ['.jpg', ...] }. */
function describeSupportedInputTypes() {
  return { extensions: INPUT_EXTENSIONS.slice() };
}

module.exports = {
  INPUT_EXTENSIONS,
  INPUT_MIME_TYPES,
  describeSupportedInputTypes,
  getInputDialogFilters,
  getInputMimeType
};
