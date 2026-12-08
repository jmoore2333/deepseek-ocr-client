// What to say under an OCR result: text that may be cut off, the backend's
// warnings, and settings the backend changed (classic script:
// window.OcrUi.resultNotes; CommonJS for unit tests). The renderer shows every
// string with textContent only.
(function (root, factory) {
  'use strict';
  const format = (typeof module === 'object' && module && module.exports)
    ? require('./format')
    : root.OcrUi.format;
  const api = factory(format);
  if (typeof module === 'object' && module && module.exports) {
    module.exports = api;
  } else {
    root.OcrUi.resultNotes = api;
  }
}(typeof globalThis !== 'undefined' ? globalThis : this, function (format) {
  'use strict';

  const WARNING_MAX_GRAPHEMES = 500;
  const WARNINGS_SHOWN = 20;
  const PAGES_SHOWN = 12;
  // The settings a run asks for, with the labels of their controls.
  const SETTINGS = [
    { key: 'base_size', label: 'Base' },
    { key: 'image_size', label: 'Size' },
    { key: 'crop_mode', label: 'Crop' }
  ];

  function pageLabel(labels, index) {
    const label = Array.isArray(labels) ? labels[index] : undefined;
    return label === undefined || label === null || label === '' ? String(index + 1) : String(label);
  }

  /**
   * Labels of the PDF pages whose output stopped at the token limit:
   * page_truncated[i] belongs to page_labels[i] (the page number in the PDF).
   */
  function truncatedPages(data) {
    const flags = data && Array.isArray(data.page_truncated) ? data.page_truncated : [];
    const labels = data && Array.isArray(data.page_labels) ? data.page_labels : [];
    const pages = [];
    flags.forEach((flag, index) => {
      if (flag === true) {
        pages.push(pageLabel(labels, index));
      }
    });
    return pages;
  }

  function joinPages(pages) {
    const shown = pages.slice(0, PAGES_SHOWN);
    const more = pages.length - shown.length;
    if (more > 0) {
      return `${shown.join(', ')} and ${more} more`;
    }
    if (shown.length <= 1) {
      return shown.join('');
    }
    return `${shown.slice(0, -1).join(', ')} and ${shown[shown.length - 1]}`;
  }

  /** One sentence about cut-off text, or '' when nothing was cut off. */
  function describeTruncation(data) {
    if (!data || typeof data !== 'object') {
      return '';
    }
    const pages = truncatedPages(data);
    if (pages.length === 1) {
      return `The text of page ${pages[0]} may be incomplete: the model stopped at its output limit on that page.`;
    }
    if (pages.length > 1) {
      return `The text of pages ${joinPages(pages)} may be incomplete: the model stopped at its output limit on those pages.`;
    }
    if (data.truncated === true) {
      return 'The text may be incomplete: the model stopped at its output limit.';
    }
    return '';
  }

  /** The backend's warnings as plain strings (never markup), without duplicates. */
  function listWarnings(data) {
    const warnings = data && Array.isArray(data.warnings) ? data.warnings : [];
    const seen = new Set();
    const list = [];
    for (const warning of warnings) {
      const text = typeof warning === 'string' ? warning.trim() : '';
      if (!text || seen.has(text)) {
        continue;
      }
      seen.add(text);
      list.push(format.truncateGraphemes(text, WARNING_MAX_GRAPHEMES));
    }
    if (list.length > WARNINGS_SHOWN) {
      const more = list.length - WARNINGS_SHOWN;
      return list.slice(0, WARNINGS_SHOWN).concat(`${more} more ${more === 1 ? 'warning' : 'warnings'} not shown.`);
    }
    return list;
  }

  function settingText(value) {
    if (value === true) {
      return 'on';
    }
    if (value === false) {
      return 'off';
    }
    return String(value);
  }

  /**
   * The settings the backend used instead of the requested ones:
   * [{label, requested, applied}] (values as text), empty when they match.
   */
  function describeSettingChanges(data) {
    const requested = data && data.requested_settings && typeof data.requested_settings === 'object'
      ? data.requested_settings : null;
    const applied = data && data.applied_settings && typeof data.applied_settings === 'object'
      ? data.applied_settings : null;
    if (!requested || !applied) {
      return [];
    }
    const changes = [];
    for (const { key, label } of SETTINGS) {
      const wanted = requested[key];
      const used = applied[key];
      if (wanted === undefined || wanted === null || used === undefined || used === null) {
        continue;
      }
      if (String(wanted) !== String(used)) {
        changes.push({ label, requested: settingText(wanted), applied: settingText(used) });
      }
    }
    return changes;
  }

  /**
   * Everything to show under a result: {truncation, warnings, settings}.
   * data: the /ocr answer (or a queue item from /queue/status).
   * settingsChosen: false when the user could not see or choose the settings
   * (Basic mode); then no setting change is listed.
   */
  function buildResultNotes(data, { settingsChosen = true } = {}) {
    return {
      truncation: describeTruncation(data),
      warnings: listWarnings(data),
      settings: settingsChosen ? describeSettingChanges(data) : []
    };
  }

  function hasNotes(notes) {
    return Boolean(notes && (notes.truncation || notes.warnings.length || notes.settings.length));
  }

  return {
    buildResultNotes,
    describeSettingChanges,
    describeTruncation,
    hasNotes,
    listWarnings,
    truncatedPages
  };
}));
