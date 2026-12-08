// Which controls are usable, and what they and the status badges say, for one
// snapshot of backend, model, OCR and queue state (classic script:
// window.OcrUi.controls; CommonJS for unit tests). Every button and badge is
// rendered from the same snapshot, so a label never disagrees with a badge.
(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module === 'object' && module && module.exports) {
    module.exports = api;
  } else {
    root.OcrUi = root.OcrUi || {};
    root.OcrUi.controls = api;
  }
}(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const NOT_READY_REASONS = {
    starting: 'The OCR engine is still starting.',
    restarting: 'The OCR engine is restarting.',
    exited: 'The OCR engine stopped. Restart it to continue.',
    error: 'The OCR engine could not start. Restart it to continue.'
  };

  const OCR_LABELS = {
    idle: 'Run OCR',
    'waiting-model': 'Waiting for model…',
    preparing: 'Preparing…',
    processing: 'Processing…'
  };

  function control(disabled, title = '', extra = {}) {
    return { disabled: Boolean(disabled), title: disabled ? title : '', ...extra };
  }

  /**
   * snapshot: {
   *   backendState: 'starting'|'ready'|'exited'|'restarting'|'error',
   *   health: null | {reachable, modelLoaded, loadingInProgress},
   *   modelLoadInFlight, modelLoadCancelRequested,
   *   ocrState: 'idle'|'waiting-model'|'preparing'|'processing',
   *   queue: {active, paused, pending, total, canRetryFailed}, queueRunInFlight,
   *   hasInput
   * }
   */
  function computeControlState(snapshot = {}) {
    const backendState = snapshot.backendState || 'starting';
    const backendReady = backendState === 'ready';
    const health = snapshot.health || null;
    const reachable = backendReady && Boolean(health && health.reachable);
    const modelLoaded = reachable && Boolean(health.modelLoaded);
    const modelLoading = backendReady && !modelLoaded
      && Boolean(snapshot.modelLoadInFlight || (reachable && health.loadingInProgress));
    const ocrState = OCR_LABELS[snapshot.ocrState] ? snapshot.ocrState : 'idle';
    const ocrBusy = ocrState !== 'idle';
    const queue = snapshot.queue || {};
    const queueBusy = Boolean(queue.active || snapshot.queueRunInFlight);
    const notReady = NOT_READY_REASONS[backendState] || NOT_READY_REASONS.starting;
    const hasInput = Boolean(snapshot.hasInput);

    let server;
    if (backendReady) {
      server = reachable
        ? { text: 'Connected', tone: 'success' }
        : { text: 'Not responding', tone: 'warning' };
    } else if (backendState === 'exited') {
      server = { text: 'Stopped', tone: 'error' };
    } else if (backendState === 'error') {
      server = { text: 'Error', tone: 'error' };
    } else {
      server = { text: backendState === 'restarting' ? 'Restarting…' : 'Starting…', tone: 'neutral' };
    }

    let model;
    if (!reachable) {
      model = { text: 'Unknown', tone: 'neutral' };
    } else if (modelLoaded) {
      model = { text: 'Loaded', tone: 'success' };
    } else if (modelLoading) {
      model = { text: 'Loading…', tone: 'warning' };
    } else {
      model = { text: 'Not loaded', tone: 'warning' };
    }

    let loadModel;
    if (modelLoaded) {
      loadModel = control(true, 'The model is loaded.', { label: 'Model Loaded ✓', loaded: true });
    } else if (modelLoading) {
      loadModel = control(true, 'The model is loading. The first load downloads it.', { label: 'Loading Model…', loaded: false });
    } else {
      loadModel = control(!backendReady, notReady, { label: 'Load Model', loaded: false });
    }

    // Shown only while a load runs; the backend stops a download at once.
    const cancelRequested = Boolean(snapshot.modelLoadCancelRequested);
    const cancelModelLoad = control(!modelLoading || cancelRequested, '', {
      visible: modelLoading,
      label: cancelRequested ? 'Canceling…' : 'Cancel Load'
    });

    let ocrTitle = '';
    if (!backendReady) {
      ocrTitle = notReady;
    } else if (!hasInput) {
      ocrTitle = 'Select an image or PDF first.';
    } else if (queueBusy) {
      ocrTitle = 'Wait for the queue to finish.';
    }
    const ocr = control(ocrBusy || Boolean(ocrTitle), ocrTitle, { label: OCR_LABELS[ocrState] });

    const queueNotReady = backendReady ? '' : notReady;
    const pending = Number(queue.pending) || 0;
    const total = Number(queue.total) || 0;
    let processTitle = queueNotReady;
    if (!processTitle && queueBusy) {
      processTitle = 'The queue is already running.';
    } else if (!processTitle && ocrBusy) {
      processTitle = 'Wait for the current OCR run to finish.';
    } else if (!processTitle && pending === 0) {
      processTitle = 'Add files to the queue first.';
    }

    return {
      backendReady,
      modelLoaded,
      modelLoading,
      notReadyReason: backendReady ? '' : notReady,
      server,
      model,
      loadModel,
      cancelModelLoad,
      ocr,
      selectInput: control(ocrBusy, 'Wait for the current OCR run to finish.'),
      clearInput: control(ocrBusy, 'Wait for the current OCR run to finish.'),
      addFiles: control(!backendReady || queueBusy, queueNotReady || 'Wait for the queue to finish.'),
      addFolder: control(!backendReady || queueBusy, queueNotReady || 'Wait for the queue to finish.'),
      processQueue: control(Boolean(processTitle), processTitle, {
        label: snapshot.queueRunInFlight ? 'Processing…' : 'Process Queue'
      }),
      pauseQueue: control(!backendReady || !queue.active || queue.paused, queueNotReady, { visible: !queue.paused }),
      resumeQueue: control(!backendReady || !queue.active || !queue.paused, queueNotReady, { visible: Boolean(queue.paused) }),
      cancelQueue: control(!backendReady || !queue.active, queueNotReady),
      retryFailed: control(!backendReady || queueBusy || !queue.canRetryFailed, queueNotReady),
      clearQueue: control(!backendReady || queueBusy || total === 0, queueNotReady),
      backendActions: control(!backendReady, notReady)
    };
  }

  return {
    NOT_READY_REASONS,
    computeControlState
  };
}));
