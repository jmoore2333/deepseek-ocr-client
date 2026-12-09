// Model loading as the backend reports it in /progress (classic script:
// window.OcrUi.modelLoad; CommonJS for unit tests). There is no time limit in
// the app: the backend ends a stalled download itself with download_failed,
// and the user can cancel a load at any time.
(function (root, factory) {
  'use strict';
  const format = (typeof module === 'object' && module && module.exports)
    ? require('./format')
    : root.OcrUi.format;
  const api = factory(format);
  if (typeof module === 'object' && module && module.exports) {
    module.exports = api;
  } else {
    root.OcrUi.modelLoad = api;
  }
}(typeof globalThis !== 'undefined' ? globalThis : this, function (format) {
  'use strict';

  // Polls in a row that may show 'idle' before a load counts as ended: the
  // backend answers /load_model before the loader thread reports progress.
  const IDLE_POLLS_BEFORE_ENDED = 4;
  const ENDED_WITHOUT_RESULT = 'The model did not finish loading. Try again; Export Diagnostics shows the last load error.';

  function percentOf(value) {
    const number = Number(value);
    return Number.isFinite(number) ? Math.max(0, Math.min(100, Math.round(number))) : 0;
  }

  function count(value) {
    const number = Number(value);
    return Number.isInteger(number) && number >= 0 ? number : null;
  }

  /** The detail of a loading /progress answer, e.g. 'Downloading the model: 1.2 GB of 6.6 GB (3 of 12 files)'. */
  function describeLoadStage(progress) {
    const data = progress && typeof progress === 'object' ? progress : {};
    if (data.stage === 'resolving') {
      return 'Checking the model files…';
    }
    if (data.stage === 'downloading') {
      const done = count(data.download_bytes);
      const total = count(data.download_total_bytes);
      let text = 'Downloading the model';
      if (done !== null && total) {
        text += `: ${format.formatBytes(done)} of ${format.formatBytes(total)}`;
      } else if (done !== null) {
        text += `: ${format.formatBytes(done)}`;
      }
      const filesDone = count(data.download_files_done);
      const filesTotal = count(data.download_files_total);
      if (filesDone !== null && filesTotal) {
        text += ` (${filesDone} of ${filesTotal} files)`;
      }
      return text;
    }
    if (data.stage === 'loading_weights') {
      return 'Loading the model onto the GPU…';
    }
    return typeof data.message === 'string' && data.message.trim() ? data.message.trim() : 'Preparing the model…';
  }

  /** 'Loading model 14%: Downloading the model: 1.2 GB of 6.6 GB'. */
  function describeLoadProgress(progress, { cancelRequested = false } = {}) {
    if (cancelRequested) {
      return 'Canceling the model load…';
    }
    const percent = percentOf(progress && progress.progress_percent);
    return `Loading model ${percent}%: ${describeLoadStage(progress)}`;
  }

  /**
   * One step of waiting for a load. progress: a /progress answer (or null
   * when it failed); health: {modelLoaded, loadingInProgress} or null;
   * idlePolls: idle answers in a row so far. Returns {outcome, idlePolls}:
   * outcome 'loaded', 'failed' (with error and error_code), 'ended' (no
   * load is running and none succeeded) or 'waiting'.
   */
  function nextLoadStep(progress, health, idlePolls = 0) {
    const status = progress && typeof progress.status === 'string' ? progress.status : '';
    if (status === 'loaded' || (health && health.modelLoaded)) {
      return { outcome: 'loaded', idlePolls: 0 };
    }
    if (status === 'error') {
      const error = typeof progress.error === 'string' && progress.error.trim()
        ? progress.error.trim()
        : 'Model loading failed.';
      const errorCode = typeof progress.error_code === 'string' && progress.error_code ? progress.error_code : 'load_failed';
      return { outcome: 'failed', error, error_code: errorCode, idlePolls: 0 };
    }
    if (status === 'loading') {
      return { outcome: 'waiting', idlePolls: 0 };
    }
    // 'idle' (or a job that runs): count it only while health says no load runs.
    const loadRuns = !health || health.loadingInProgress;
    const nextIdle = loadRuns ? 0 : idlePolls + 1;
    if (nextIdle >= IDLE_POLLS_BEFORE_ENDED) {
      return { outcome: 'ended', error: ENDED_WITHOUT_RESULT, error_code: 'load_failed', idlePolls: nextIdle };
    }
    return { outcome: 'waiting', idlePolls: nextIdle };
  }

  return {
    ENDED_WITHOUT_RESULT,
    IDLE_POLLS_BEFORE_ENDED,
    describeLoadProgress,
    describeLoadStage,
    nextLoadStep
  };
}));
