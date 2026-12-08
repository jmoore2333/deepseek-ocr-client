// Which files the app takes, and what to say about the ones it skips (classic
// script: window.OcrUi.inputTypes; CommonJS for unit tests). The list itself
// comes from main (lib/input-types.js) through appAPI.getSupportedInputTypes().
(function (root, factory) {
  'use strict';
  const format = (typeof module === 'object' && module && module.exports)
    ? require('./format')
    : root.OcrUi.format;
  const api = factory(format);
  if (typeof module === 'object' && module && module.exports) {
    module.exports = api;
  } else {
    root.OcrUi.inputTypes = api;
  }
}(typeof globalThis !== 'undefined' ? globalThis : this, function (format) {
  'use strict';

  const NAMES_SHOWN = 5;
  const NAME_MAX_GRAPHEMES = 60;
  const REASON_MAX_GRAPHEMES = 80;

  // Short reasons for files the backend or main skipped, by error_code.
  const SKIP_REASONS = {
    unsupported_file: 'not an image or PDF',
    pdf_invalid: 'unreadable or password-protected PDF',
    too_large: 'too large',
    file_missing: 'file not found',
    file_unreadable: 'could not be read',
    invalid_input: 'could not be stored',
    internal_error: 'unexpected error',
    backend_unreachable: 'not sent, the OCR engine stopped answering'
  };

  function normalizeExtensions(extensions) {
    return Array.from(extensions || [], (extension) => String(extension).toLowerCase());
  }

  /** 'JPG, JPEG, PNG, GIF, BMP, WEBP or PDF' for ['.jpg', ..., '.pdf']. */
  function describeTypeList(extensions) {
    const labels = normalizeExtensions(extensions).map((extension) => extension.replace(/^\./, '').toUpperCase());
    if (labels.length <= 1) {
      return labels.join('');
    }
    return `${labels.slice(0, -1).join(', ')} or ${labels[labels.length - 1]}`;
  }

  function isSupportedName(name, extensions) {
    const extension = format.getExtension(name);
    return Boolean(extension) && normalizeExtensions(extensions).includes(extension);
  }

  /**
   * Splits dropped files by type: { accepted: [file], rejected: [file] }.
   * getName(file) gives the file's name (File.name by default).
   */
  function partitionByType(files, extensions, getName = (file) => file && file.name) {
    const accepted = [];
    const rejected = [];
    for (const file of Array.from(files || [])) {
      (isSupportedName(getName(file), extensions) ? accepted : rejected).push(file);
    }
    return { accepted, rejected };
  }

  function nameList(names) {
    const shown = names.slice(0, NAMES_SHOWN).map((name) => format.truncateGraphemes(String(name), NAME_MAX_GRAPHEMES));
    const more = names.length > NAMES_SHOWN ? `, and ${names.length - NAMES_SHOWN} more` : '';
    return `${shown.join(', ')}${more}`;
  }

  /**
   * 'Skipped 2 files that are not JPG, … or PDF: notes.txt, b.docx.', or ''
   * when nothing was skipped. names: the skipped files' names.
   */
  function describeUnsupportedFiles(names, extensions) {
    const list = Array.from(names || [], (name) => String(name || 'Unnamed file'));
    if (list.length === 0) {
      return '';
    }
    const subject = list.length === 1 ? '1 file that is not' : `${list.length} files that are not`;
    return `Skipped ${subject} ${describeTypeList(extensions) || 'a supported type'}: ${nameList(list)}.`;
  }

  function skipReason(entry) {
    const code = entry && typeof entry.error_code === 'string' ? entry.error_code : '';
    const reason = entry && typeof entry.reason === 'string' ? entry.reason.trim() : '';
    if (code === 'too_large' && /queue is full/i.test(reason)) {
      return 'the queue is full';
    }
    if (Object.prototype.hasOwnProperty.call(SKIP_REASONS, code)) {
      return SKIP_REASONS[code];
    }
    return reason ? format.truncateGraphemes(reason.split(/\r?\n/)[0], REASON_MAX_GRAPHEMES) : 'not added';
  }

  /**
   * 'Skipped 2 files: notes.txt (not an image or PDF), big.pdf (too large).',
   * or '' for none. skipped: add-to-queue's data.skipped
   * [{filename, reason, error_code}].
   */
  function describeSkippedUploads(skipped) {
    const entries = Array.isArray(skipped) ? skipped.filter((entry) => entry && typeof entry === 'object') : [];
    if (entries.length === 0) {
      return '';
    }
    const named = entries.slice(0, NAMES_SHOWN).map((entry) => {
      const name = format.truncateGraphemes(String(entry.filename || 'Unnamed file'), NAME_MAX_GRAPHEMES);
      return `${name} (${skipReason(entry)})`;
    });
    const more = entries.length > NAMES_SHOWN ? `, and ${entries.length - NAMES_SHOWN} more` : '';
    return `Skipped ${entries.length} ${entries.length === 1 ? 'file' : 'files'}: ${named.join(', ')}${more}.`;
  }

  return {
    NAMES_SHOWN,
    describeSkippedUploads,
    describeTypeList,
    describeUnsupportedFiles,
    isSupportedName,
    partitionByType
  };
}));
