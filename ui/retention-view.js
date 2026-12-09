// Wording for the results-retention UI: limits, cleanup previews, the
// startup-cleanup confirmation and cleanup reports (classic script:
// window.OcrUi.retention; CommonJS for unit tests).
(function (root, factory) {
  'use strict';
  const format = (typeof module === 'object' && module && module.exports)
    ? require('./format')
    : root.OcrUi.format;
  const api = factory(format);
  if (typeof module === 'object' && module && module.exports) {
    module.exports = api;
  } else {
    root.OcrUi.retention = api;
  }
}(typeof globalThis !== 'undefined' ? globalThis : this, function (format) {
  'use strict';

  function plural(count, singular, pluralForm = `${singular}s`) {
    return `${count} ${count === 1 ? singular : pluralForm}`;
  }

  function limitsOf(criteria) {
    const days = Math.max(0, Math.floor(Number(criteria && criteria.outputRetentionDays) || 0));
    const runs = Math.max(0, Math.floor(Number(criteria && criteria.maxQueueRuns) || 0));
    return { days, runs };
  }

  // 'Unlimited' for 0, else '30 days' / '40 runs'.
  function formatLimit(value, unit) {
    const numeric = Math.max(0, Math.floor(Number(value) || 0));
    return numeric === 0 ? 'Unlimited' : plural(numeric, unit);
  }

  function describeRetentionLimits(criteria) {
    const { days, runs } = limitsOf(criteria);
    if (days === 0 && runs === 0) {
      return 'Unlimited: results are kept until you delete them.';
    }
    const parts = [];
    if (days > 0) {
      parts.push(`older than ${plural(days, 'day')}`);
    }
    if (runs > 0) {
      parts.push(`beyond the newest ${plural(runs, 'run')}`);
    }
    return `Cleanup deletes runs ${parts.join(', and runs ')}.`;
  }

  const REASON_LABELS = {
    'older-than-limit': (criteria) => `Older than ${plural(limitsOf(criteria).days, 'day')}`,
    'beyond-run-limit': (criteria) => `Beyond the newest ${plural(limitsOf(criteria).runs, 'run')}`
  };

  function describeReasons(reasons, criteria) {
    return (Array.isArray(reasons) ? reasons : [])
      .map((reason) => (REASON_LABELS[reason] ? REASON_LABELS[reason](criteria) : String(reason)))
      .join('; ');
  }

  // Locale date and time for an ISO timestamp, or the input when unparsable.
  function formatRunDate(isoText) {
    const date = new Date(isoText);
    if (Number.isNaN(date.getTime())) {
      return String(isoText ?? '');
    }
    return date.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
  }

  /**
   * What the cleanup dialog says for a preview: {empty, heading, intro,
   * rows: [{id, date, size, reason}], total, confirmLabel}.
   */
  function describePreview(preview) {
    const runs = Array.isArray(preview && preview.runs) ? preview.runs : [];
    const criteria = (preview && preview.criteria) || {};
    const outputsDir = (preview && preview.outputsDir) || 'the outputs folder';
    if (preview && preview.unlimited) {
      return {
        empty: true,
        heading: 'Nothing to clean up',
        intro: 'Retention is unlimited, so no results are selected for deletion. Set a number of days or runs first.',
        rows: [],
        total: '',
        confirmLabel: ''
      };
    }
    if (runs.length === 0) {
      return {
        empty: true,
        heading: 'Nothing to clean up',
        intro: `No runs in ${outputsDir} match these limits. ${describeRetentionLimits(criteria)}`,
        rows: [],
        total: '',
        confirmLabel: ''
      };
    }
    const totalBytes = Number(preview.totalBytes) || 0;
    return {
      empty: false,
      heading: `Delete ${plural(runs.length, 'run')}?`,
      intro: `These folders in ${outputsDir} will be permanently deleted. Nothing else is touched, and runs created after this list are kept.`,
      rows: runs.map((run) => ({
        id: String(run.id),
        date: formatRunDate(run.modifiedAt),
        size: format.formatBytes(run.sizeBytes),
        reason: describeReasons(run.reasons, criteria)
      })),
      total: `${plural(runs.length, 'run')}, ${format.formatBytes(totalBytes)} in total. ${plural(Number(preview.keptRuns) || 0, 'run')} will be kept.`,
      confirmLabel: `Delete ${plural(runs.length, 'run')}`
    };
  }

  /**
   * The startup-cleanup confirmation: what will be deleted at every launch.
   * preview (optional) is what that would delete right now.
   */
  function describeStartupCleanup(criteria, outputsDir, preview) {
    const { days, runs } = limitsOf(criteria);
    const where = outputsDir || 'the outputs folder';
    if (days === 0 && runs === 0) {
      return {
        heading: 'Turn on cleanup at startup?',
        body: 'Retention is unlimited, so cleanup at startup would not delete anything. Set a number of days or runs first.',
        now: '',
        allowed: false
      };
    }
    const parts = [];
    if (days > 0) {
      parts.push(`that are older than ${plural(days, 'day')}`);
    }
    if (runs > 0) {
      parts.push(`beyond the newest ${plural(runs, 'run')}`);
    }
    const count = Array.isArray(preview && preview.runs) ? preview.runs.length : null;
    let now = '';
    if (count !== null) {
      now = count === 0
        ? 'Right now that would delete nothing.'
        : `Right now that would delete ${plural(count, 'run')} (${format.formatBytes(preview.totalBytes)}).`;
    }
    return {
      heading: 'Turn on cleanup at startup?',
      body: `Every time the app starts, it will permanently delete the result folders (queue_… and single_…) in ${where} ${parts.join(', and the runs ')}, without asking again. Deleted results cannot be recovered.`,
      now,
      allowed: true
    };
  }

  const SKIP_LABELS = {
    'no-longer-matches': 'changed since the preview',
    'not-found': 'already gone',
    'not-a-run': 'not a run folder'
  };

  // One status line for a cleanup (or startup cleanup) report.
  function describeCleanupReport(report) {
    const removed = Number(report && report.removedQueueRuns) || 0;
    const parts = [`Deleted ${plural(removed, 'run')} (${format.formatBytes(Number(report && report.removedQueueBytes) || 0)}).`];
    const skipped = Array.isArray(report && report.skipped) ? report.skipped : [];
    if (skipped.length > 0) {
      const reasons = [...new Set(skipped.map((entry) => SKIP_LABELS[entry.reason] || entry.reason))];
      parts.push(`Kept ${plural(skipped.length, 'run')} (${reasons.join(', ')}).`);
    }
    const errors = Array.isArray(report && report.errors) ? report.errors : [];
    if (errors.length > 0) {
      parts.push(`${plural(errors.length, 'run')} could not be deleted.`);
    }
    return parts.join(' ');
  }

  /**
   * Notices about startup cleanup for the message area, which both UI modes
   * show (the retention settings are in Advanced mode only):
   * [{tone: 'warning'|'info', title, text}]. notices: get-retention-policy's
   * {startupCleanupNeedsConfirmation, lastStartupCleanup}.
   */
  function describeStartupNotices(notices) {
    const result = [];
    if (!notices || typeof notices !== 'object') {
      return result;
    }
    if (notices.startupCleanupNeedsConfirmation) {
      result.push({
        tone: 'warning',
        title: 'Cleanup at startup is paused',
        text: 'It was turned on by an older version of the app, changed outside it, or confirmed for another results folder, so nothing was deleted at startup. It stays off until you confirm what it deletes under Results Retention (Advanced mode).'
      });
    }
    const report = notices.lastStartupCleanup;
    const removed = Number(report && report.removedQueueRuns) || 0;
    const errors = Array.isArray(report && report.errors) ? report.errors.length : 0;
    if (report && (removed > 0 || errors > 0)) {
      result.push({
        tone: 'info',
        title: 'Cleanup at startup',
        text: describeCleanupReport(report)
      });
    }
    return result;
  }

  return {
    describeCleanupReport,
    describePreview,
    describeRetentionLimits,
    describeStartupCleanup,
    describeStartupNotices,
    formatLimit,
    formatRunDate
  };
}));
