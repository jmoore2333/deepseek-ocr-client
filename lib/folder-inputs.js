'use strict';

// Which entries of a folder chosen with "Add Folder" become queue inputs.
//
// Only regular files with a supported extension are queued. Hidden files are
// skipped, which covers macOS AppleDouble companions ('._scan.png') that are
// written next to every file copied to FAT/exFAT volumes and some network
// shares: they carry metadata, not images, and would only fail in the queue.
// Symlinks, sockets and other non-regular entries are skipped, and the import
// is not recursive.

const path = require('path');

/**
 * entries: fs.Dirent[] of one folder; supportedExtensions: lower-case
 * extensions with the dot ('.png'). Returns
 * {files: [name] (sorted), skipped: [{name, reason}], skippedFolders: n}
 * where reason is 'hidden', 'not-a-file' or 'unsupported-type'.
 */
function classifyFolderEntries(entries, supportedExtensions) {
  const supported = new Set(Array.from(supportedExtensions || [], (ext) => String(ext).toLowerCase()));
  const files = [];
  const skipped = [];
  let skippedFolders = 0;

  for (const entry of entries || []) {
    const name = String(entry.name);
    if (name.startsWith('.')) {
      if (!entry.isDirectory()) {
        skipped.push({ name, reason: 'hidden' });
      }
      continue;
    }
    if (entry.isDirectory()) {
      skippedFolders += 1;
      continue;
    }
    if (!entry.isFile()) {
      skipped.push({ name, reason: 'not-a-file' });
      continue;
    }
    if (!supported.has(path.extname(name).toLowerCase())) {
      skipped.push({ name, reason: 'unsupported-type' });
      continue;
    }
    files.push(name);
  }

  files.sort((a, b) => a.localeCompare(b));
  return { files, skipped, skippedFolders };
}

module.exports = {
  classifyFolderEntries
};
