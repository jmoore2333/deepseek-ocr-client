// Content of the queue completion summary (classic script:
// window.OcrUi.queueSummary; CommonJS for unit tests). The renderer builds the
// DOM from this with textContent only.
(function (root, factory) {
  'use strict';
  const retention = (typeof module === 'object' && module && module.exports)
    ? require('./retention-view')
    : root.OcrUi.retention;
  const api = factory(retention);
  if (typeof module === 'object' && module && module.exports) {
    module.exports = api;
  } else {
    root.OcrUi.queueSummary = api;
  }
}(typeof globalThis !== 'undefined' ? globalThis : this, function (retention) {
  'use strict';

  function count(value) {
    const numeric = Number(value);
    return Number.isFinite(numeric) && numeric >= 0 ? Math.floor(numeric) : 0;
  }

  /**
   * data: the /queue/process response. retentionPolicy (optional): the saved
   * limits, for the note on how long results are kept. Returns
   * {title, tone, rows: [{label, value, tone}], location, note}; location is
   * null when the run created no results folder (queue_folder null/empty).
   */
  function summarizeQueueRun(data, retentionPolicy) {
    const source = data && typeof data === 'object' ? data : {};
    const total = count(source.total);
    const completed = count(source.completed);
    const failed = count(source.failed);
    const canceled = Boolean(source.canceled);
    const location = typeof source.queue_folder === 'string' && source.queue_folder.trim()
      ? source.queue_folder
      : null;

    let title;
    let tone;
    if (total === 0 && !canceled) {
      title = 'Nothing to process';
      tone = 'neutral';
    } else if (canceled) {
      title = 'Queue stopped';
      tone = 'warning';
    } else if (failed > 0) {
      title = completed > 0 ? 'Queue finished with errors' : 'Queue failed';
      tone = 'error';
    } else {
      title = 'Queue complete';
      tone = 'success';
    }

    const rows = [
      { label: 'Total files', value: String(total), tone: '' },
      { label: 'Completed', value: String(completed), tone: completed > 0 ? 'success' : '' },
      { label: 'Failed', value: String(failed), tone: failed > 0 ? 'error' : '' }
    ];
    if (canceled) {
      rows.push({ label: 'Canceled', value: 'Yes: items not yet processed stay in the queue', tone: 'warning' });
    }

    let note;
    if (location) {
      const keep = retentionPolicy
        ? retention.describeRetentionLimits(retentionPolicy)
        : 'Results are kept until you delete them.';
      note = `Use "Open Output Folder" to view the results. ${keep}`;
    } else if (total === 0) {
      note = 'No files were waiting in the queue, so no results folder was created.';
    } else {
      note = 'The OCR engine did not report a results folder.';
    }

    return { title, tone, rows, location, note };
  }

  return {
    summarizeQueueRun
  };
}));
