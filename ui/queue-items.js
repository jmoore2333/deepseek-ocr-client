// The actions each queue item offers (classic script: window.OcrUi.queueItems;
// CommonJS for unit tests). Main resolves every folder and file by the item's
// id (lib/queue-item-results.js); this only decides which buttons to show.
(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module === 'object' && module && module.exports) {
    module.exports = api;
  } else {
    root.OcrUi = root.OcrUi || {};
    root.OcrUi.queueItems = api;
  }
}(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const QUEUE_STATUSES = Object.freeze(['pending', 'processing', 'completed', 'failed', 'canceled']);
  // Same names as lib/queue-item-results.js: the OCR text of an item.
  const RESULT_TEXT_FILES = Object.freeze(['result.mmd', 'result.txt']);
  const RETRYABLE_STATUSES = Object.freeze(['failed', 'canceled']);
  const REMOVABLE_STATUSES = Object.freeze(['pending', 'failed', 'canceled']);

  /** 'Show in Finder' (macOS), 'Show in Explorer' (Windows) or 'Show in Folder'. */
  function fileManagerLabel(platform) {
    if (platform === 'darwin') {
      return 'Show in Finder';
    }
    if (platform === 'win32') {
      return 'Show in Explorer';
    }
    return 'Show in Folder';
  }

  function normalizeStatus(status) {
    return QUEUE_STATUSES.includes(status) ? status : 'unknown';
  }

  function hasResultText(item) {
    const files = item && Array.isArray(item.result_files) ? item.result_files : [];
    return RESULT_TEXT_FILES.some((name) => files.includes(name));
  }

  /**
   * The buttons for one item, in order: [{action, label, ariaLabel}].
   * action: 'open' (its results folder), 'copy' (its result text), 'show'
   * (its result file in the file manager), 'retry' (failed or canceled, while
   * no run is going) or 'remove' (pending, failed or canceled, while no run is
   * going: a failed item whose uploaded copy is gone can only be removed).
   * context: {queueBusy, platform}.
   */
  function queueItemActions(item, { queueBusy = false, platform = '' } = {}) {
    if (!item || typeof item !== 'object') {
      return [];
    }
    const status = normalizeStatus(item.status);
    const name = String(item.filename ?? '');
    const actions = [];
    const add = (action, label, ariaLabel) => actions.push({ action, label, ariaLabel });
    const hasFolder = typeof item.output_dir === 'string' && item.output_dir.length > 0;
    if (status === 'completed' && hasResultText(item)) {
      add('copy', 'Copy', `Copy the text of ${name}`);
    }
    if (hasFolder && (status === 'completed' || status === 'failed' || status === 'canceled')) {
      add('open', 'Open', `Open the results folder of ${name}`);
    }
    if (status === 'completed' && hasResultText(item)) {
      const label = fileManagerLabel(platform);
      add('show', label, `${label}: the result file of ${name}`);
    }
    if (RETRYABLE_STATUSES.includes(status) && !queueBusy) {
      add('retry', 'Retry', `Retry ${name}`);
    }
    if (REMOVABLE_STATUSES.includes(status) && !queueBusy) {
      add('remove', 'Remove', `Remove ${name} from the queue`);
    }
    return actions;
  }

  return {
    QUEUE_STATUSES,
    RESULT_TEXT_FILES,
    fileManagerLabel,
    normalizeStatus,
    queueItemActions
  };
}));
