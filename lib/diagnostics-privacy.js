'use strict';

// Privacy filter for the diagnostics bundle users are asked to share.
//
// The bundle keeps what helps troubleshooting (versions, states, sizes, log
// lines) and removes what identifies the user's documents: the home folder
// becomes '~', file names become stable per-bundle ids such as
// <file:1a2b3c4d>.pdf, and fields that carry OCR'd text or page images are
// replaced by a marker.

const crypto = require('crypto');

const DOCUMENT_EXTENSIONS = ['pdf', 'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp', 'tif', 'tiff'];
// Backend fields that hold document text or point at rendered pages.
const DOCUMENT_CONTENT_KEYS = new Set(['raw_token_stream', 'raw_tokens', 'result', 'page_texts', 'current_page_image']);
// Backend fields whose values are input or page file names/paths.
const FILE_NAME_KEYS = new Set(['filename', 'image_path', 'temp_path', 'current_image_path']);
const OMITTED_MARKER = '[omitted: document content]';
// Stems shorter than this, or without a letter, are too common to replace safely.
const MIN_STEM_LENGTH = 3;
// Case-insensitive extension without the 'i' flag, which would also loosen the known names.
const anyCase = (word) => [...word].map((letter) => `[${letter}${letter.toUpperCase()}]`).join('');
// A file-like token: starts with a letter, digit or underscore, no separators or quotes.
const GENERIC_FILE_NAME = `[\\p{L}\\p{N}_][^\\s"'<>|*?:/\\\\\\[\\]{},;=]*\\.(?:${DOCUMENT_EXTENSIONS.map(anyCase).join('|')})`;

function escapeRegExp(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function baseName(filePath) {
  const trimmed = String(filePath || '').replace(/[\\/]+$/, '');
  return trimmed.slice(Math.max(trimmed.lastIndexOf('/'), trimmed.lastIndexOf('\\')) + 1);
}

function extensionOf(name) {
  const dot = name.lastIndexOf('.');
  return dot > 0 ? name.slice(dot) : '';
}

function isPlainObject(value) {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

function homeDirVariants(homeDir, platform) {
  if (!homeDir) {
    return [];
  }
  const variants = new Set([homeDir]);
  if (platform === 'win32') {
    variants.add(homeDir.replace(/\\/g, '/'));
    // As it appears inside JSON text in a log line.
    variants.add(homeDir.replace(/\\/g, '\\\\'));
  }
  return [...variants].sort((a, b) => b.length - a.length);
}

/**
 * Create a redactor for one bundle.
 *  - homeDir: replaced by '~' (case-insensitive on macOS and Windows)
 *  - fileNames: names or paths of documents seen this session; their base
 *    names (and distinctive stems, as used in output folder names) are hashed
 *  - secrets: strings removed outright (e.g. the API token)
 * Any other token that looks like an image or PDF file name is hashed too.
 */
function createRedactor({
  homeDir = '',
  platform = process.platform,
  fileNames = [],
  secrets = [],
  key = crypto.randomBytes(16)
} = {}) {
  const idFor = (name) => crypto.createHmac('sha256', key).update(name).digest('hex').slice(0, 8);

  const replacements = new Map();
  for (const entry of fileNames) {
    const name = baseName(entry);
    if (!name || replacements.has(name)) {
      continue;
    }
    const extension = extensionOf(name);
    const id = idFor(name);
    replacements.set(name, `<file:${id}>${extension}`);
    const stem = extension ? name.slice(0, -extension.length) : '';
    if (stem.length >= MIN_STEM_LENGTH && /\p{L}/u.test(stem) && !replacements.has(stem)) {
      replacements.set(stem, `<file:${id}>`);
    }
  }
  const literalAlternatives = [...replacements.keys()]
    .sort((a, b) => b.length - a.length)
    .map(escapeRegExp);
  // One pass over the text, so a replacement is never matched again.
  const namePattern = new RegExp(
    `(?<![\\p{L}\\p{N}])(?:${[...literalAlternatives, GENERIC_FILE_NAME].join('|')})(?![\\p{L}\\p{N}])`,
    'gu'
  );

  const homeFlags = platform === 'win32' || platform === 'darwin' ? 'gi' : 'g';
  const homePatterns = homeDirVariants(homeDir, platform)
    .map((variant) => new RegExp(`${escapeRegExp(variant)}(?=$|[\\\\/\\s"'<>,;:)\\]}])`, homeFlags));
  const secretValues = secrets.filter((secret) => typeof secret === 'string' && secret.length >= 8);

  function text(value) {
    let result = String(value);
    for (const secret of secretValues) {
      result = result.split(secret).join('<redacted>');
    }
    result = result.replace(namePattern, (match) => {
      const known = replacements.get(match);
      if (known) {
        return known;
      }
      return `<file:${idFor(match)}>${extensionOf(match).toLowerCase()}`;
    });
    for (const pattern of homePatterns) {
      result = result.replace(pattern, '~');
    }
    return result;
  }

  function value(input) {
    if (typeof input === 'string') {
      return text(input);
    }
    if (Array.isArray(input)) {
      return input.map(value);
    }
    if (isPlainObject(input)) {
      return Object.fromEntries(Object.entries(input).map(([entryKey, entryValue]) => [entryKey, value(entryValue)]));
    }
    return input;
  }

  return { text, value };
}

/**
 * Copy of the backend /diagnostics payload without document content and
 * without its log tail (exported separately, and only when the user agrees).
 */
function sanitizeBackendDiagnostics(diagnostics) {
  if (!isPlainObject(diagnostics)) {
    return diagnostics === undefined ? null : diagnostics;
  }
  const strip = (input) => {
    if (Array.isArray(input)) {
      return input.map(strip);
    }
    if (!isPlainObject(input)) {
      return input;
    }
    const output = {};
    for (const [entryKey, entryValue] of Object.entries(input)) {
      if (DOCUMENT_CONTENT_KEYS.has(entryKey)) {
        const empty = entryValue === null || entryValue === undefined || entryValue === '' ||
          (Array.isArray(entryValue) && entryValue.length === 0);
        output[entryKey] = empty ? entryValue : OMITTED_MARKER;
      } else {
        output[entryKey] = strip(entryValue);
      }
    }
    return output;
  };
  const { logs_tail: _logsTail, ...rest } = diagnostics;
  return strip(rest);
}

/** File names and paths named anywhere in a backend payload (queue items, current file). */
function collectFileNames(input, names = new Set()) {
  if (Array.isArray(input)) {
    input.forEach((item) => collectFileNames(item, names));
  } else if (isPlainObject(input)) {
    for (const [entryKey, entryValue] of Object.entries(input)) {
      if (FILE_NAME_KEYS.has(entryKey) && typeof entryValue === 'string' && entryValue) {
        names.add(entryValue);
      } else {
        collectFileNames(entryValue, names);
      }
    }
  }
  return names;
}

module.exports = {
  OMITTED_MARKER,
  collectFileNames,
  createRedactor,
  sanitizeBackendDiagnostics
};
