// Text and path helpers for the renderer (classic script: window.OcrUi.format;
// CommonJS for unit tests). No DOM, no Node APIs.
(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module === 'object' && module && module.exports) {
    module.exports = api;
  } else {
    root.OcrUi = root.OcrUi || {};
    root.OcrUi.format = api;
  }
}(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const WINDOWS_DRIVE_PATH = /^[A-Za-z]:[\\/]/;

  // Percent-encode one path segment. Everything that URL syntax could read as
  // a delimiter ('#', '?', '%', ...) is encoded, so the file URL names exactly
  // this file; Chromium decodes it back to the same bytes.
  function encodeSegment(segment) {
    return encodeURIComponent(segment);
  }

  /**
   * file: URL for an absolute local path (POSIX, Windows drive or UNC), or
   * null for anything else. Raw paths must never be assigned to img.src:
   * '#', '?' and '%XX' in file names change which file is requested.
   */
  function toFileUrl(filePath) {
    if (typeof filePath !== 'string' || !filePath || filePath.includes('\0')) {
      return null;
    }
    let value = filePath;
    // Win32 namespace prefixes: \\?\C:\x and \\?\UNC\server\share\x.
    if (/^\\\\\?\\UNC\\/i.test(value)) {
      value = `\\\\${value.slice(8)}`;
    } else if (/^\\\\\?\\[A-Za-z]:\\/.test(value)) {
      value = value.slice(4);
    }

    if (WINDOWS_DRIVE_PATH.test(value)) {
      const segments = value.slice(3).split(/[\\/]+/);
      return `file:///${value.slice(0, 2).toUpperCase()}/${segments.map(encodeSegment).join('/')}`;
    }
    if (/^\\\\[^\\/]+[\\/]/.test(value)) {
      const parts = value.slice(2).split(/[\\/]+/);
      const host = parts.shift();
      return `file://${encodeSegment(host)}/${parts.map(encodeSegment).join('/')}`;
    }
    if (value.startsWith('/')) {
      // On POSIX a backslash is an ordinary file-name character.
      return `file://${value.split('/').map(encodeSegment).join('/')}`;
    }
    return null;
  }

  function splitGraphemes(text) {
    const value = String(text ?? '');
    if (typeof Intl !== 'undefined' && typeof Intl.Segmenter === 'function') {
      return Array.from(new Intl.Segmenter(undefined, { granularity: 'grapheme' }).segment(value), (part) => part.segment);
    }
    return Array.from(value);
  }

  // Shorten to maxGraphemes user-perceived characters (never splitting an
  // emoji, a surrogate pair or a combining sequence), adding an ellipsis.
  function truncateGraphemes(text, maxGraphemes, ellipsis = '…') {
    const value = String(text ?? '');
    const limit = Math.max(0, Math.floor(Number(maxGraphemes) || 0));
    const graphemes = splitGraphemes(value);
    if (graphemes.length <= limit) {
      return value;
    }
    return `${graphemes.slice(0, limit).join('')}${ellipsis}`;
  }

  // Separators IMEs produce for page ranges, after NFKC (which already maps
  // full-width digits, '，' and '－' to ASCII).
  const RANGE_COMMAS = /[、､﹐﹑]/g;
  const RANGE_DASHES = /[~〜‐‑‒–—―−ー－]/g;

  /**
   * Normalize a PDF page range typed with any keyboard or IME ('１－３，５'
   * -> '1-3,5') and check it with the backend's rules: comma-separated pages
   * or ranges, pages >= 1, open ranges ('3-', '-5') allowed, start <= end.
   * Returns {value, error}; value is '' for "all pages", error is null or a
   * message.
   */
  function normalizePageRange(input) {
    const text = String(input ?? '')
      .normalize('NFKC')
      .replace(RANGE_COMMAS, ',')
      .replace(RANGE_DASHES, '-')
      .trim();
    if (!text) {
      return { value: '', error: null };
    }
    if (!/^[0-9,\-\s]+$/.test(text)) {
      return { value: text, error: 'Use page numbers and ranges such as 1-3,5.' };
    }
    const tokens = [];
    for (const rawToken of text.split(',')) {
      const token = rawToken.trim();
      if (!token) {
        continue;
      }
      const parts = token.split('-');
      if (parts.length > 2) {
        return { value: text, error: `"${token}" is not a page or a range.` };
      }
      const bounds = parts.map((part) => part.trim());
      if (bounds.some((part) => part && !/^\d+$/.test(part))) {
        return { value: text, error: `"${token}" is not a page or a range.` };
      }
      if (bounds.some((part) => part && Number(part) < 1)) {
        return { value: text, error: 'Page numbers start at 1.' };
      }
      if (bounds.length === 2) {
        if (!bounds[0] && !bounds[1]) {
          return { value: text, error: `"${token}" is not a page or a range.` };
        }
        if (bounds[0] && bounds[1] && Number(bounds[0]) > Number(bounds[1])) {
          return { value: text, error: `The range "${token}" ends before it starts.` };
        }
      }
      tokens.push(bounds.join('-'));
    }
    if (tokens.length === 0) {
      return { value: '', error: null };
    }
    return { value: tokens.join(','), error: null };
  }

  const KANA = /[\u3040-\u30ff\u31f0-\u31ff\uff66-\uff9f]/;
  const HANGUL = /[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]/;
  const HAN = /[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]/;

  /**
   * BCP 47 language for CJK text so Chromium picks matching glyph forms
   * (Japanese kanji are not drawn with Chinese forms): 'ja' when kana appear,
   * 'ko' for Hangul, 'zh' for Han only, otherwise '' (no CJK).
   */
  function detectCjkLanguage(text) {
    const value = String(text ?? '');
    if (KANA.test(value)) {
      return 'ja';
    }
    if (HANGUL.test(value)) {
      return 'ko';
    }
    if (HAN.test(value)) {
      return 'zh';
    }
    return '';
  }

  const FIRST_LETTER = /\p{L}/u;
  const RTL_LETTER = /[\p{Script=Arabic}\p{Script=Hebrew}\p{Script=Syriac}\p{Script=Thaana}\p{Script=Nko}\p{Script=Samaritan}\p{Script=Mandaic}\p{Script=Adlam}]/u;

  /**
   * 'rtl' or 'ltr' from the first letter of the text (as dir="auto" decides),
   * or '' when it has no letters.
   */
  function detectTextDirection(text) {
    const match = String(text ?? '').match(FIRST_LETTER);
    if (!match) {
      return '';
    }
    return RTL_LETTER.test(match[0]) ? 'rtl' : 'ltr';
  }

  function formatBytes(bytes) {
    const numeric = Number(bytes);
    if (!Number.isFinite(numeric) || numeric < 0) {
      return 'Unknown';
    }
    if (numeric === 0) {
      return '0 B';
    }
    const units = ['B', 'KB', 'MB', 'GB', 'TB'];
    let value = numeric;
    let unitIndex = 0;
    while (value >= 1024 && unitIndex < units.length - 1) {
      value /= 1024;
      unitIndex += 1;
    }
    return `${value.toFixed(unitIndex === 0 ? 0 : 1)} ${units[unitIndex]}`;
  }

  // Path helpers for POSIX and Windows paths alike (the renderer has no Node 'path').
  function getBaseName(filePath) {
    const trimmed = String(filePath || '').replace(/[\\/]+$/, '');
    return trimmed.slice(Math.max(trimmed.lastIndexOf('/'), trimmed.lastIndexOf('\\')) + 1);
  }

  // Lower-cased extension including the dot; '' for dotfiles such as '.env'.
  function getExtension(filePath) {
    const name = getBaseName(filePath);
    const dot = name.lastIndexOf('.');
    return dot > 0 && name !== '..' ? name.slice(dot).toLowerCase() : '';
  }

  return {
    detectCjkLanguage,
    detectTextDirection,
    formatBytes,
    getBaseName,
    getExtension,
    normalizePageRange,
    splitGraphemes,
    toFileUrl,
    truncateGraphemes
  };
}));
