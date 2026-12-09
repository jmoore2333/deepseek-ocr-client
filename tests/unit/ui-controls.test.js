'use strict';

const assert = require('node:assert/strict');
const { describe, it } = require('node:test');

const { computeControlState } = require('../../ui/controls');

const READY_HEALTH = { reachable: true, modelLoaded: false, loadingInProgress: false };
const IDLE_QUEUE = { active: false, paused: false, pending: 2, total: 2, canRetryFailed: false };

function state(overrides = {}) {
  return computeControlState({
    backendState: 'ready',
    health: READY_HEALTH,
    modelLoadInFlight: false,
    ocrState: 'idle',
    queue: IDLE_QUEUE,
    queueRunInFlight: false,
    hasInput: true,
    ...overrides
  });
}

const BACKEND_CONTROLS = ['loadModel', 'ocr', 'addFiles', 'addFolder', 'processQueue', 'backendActions'];

describe('computeControlState', () => {
  it('disables backend-dependent controls, with a reason, until the backend is ready and after it stops', () => {
    for (const backendState of ['starting', 'restarting', 'exited', 'error']) {
      const controls = state({ backendState, health: null });
      for (const name of BACKEND_CONTROLS) {
        assert.equal(controls[name].disabled, true, `${backendState} ${name}`);
        assert.ok(controls[name].title, `${backendState} ${name} has a tooltip`);
      }
      assert.equal(controls.model.text, 'Unknown');
      assert.equal(controls.loadModel.label, 'Load Model');
    }
    assert.deepEqual(state({ backendState: 'exited' }).server, { text: 'Stopped', tone: 'error' });
    assert.deepEqual(state({ backendState: 'starting' }).server, { text: 'Starting…', tone: 'neutral' });
    assert.deepEqual(state({ backendState: 'error' }).server, { text: 'Error', tone: 'error' });

    const ready = state();
    for (const name of BACKEND_CONTROLS) {
      assert.equal(ready[name].disabled, false, name);
      assert.equal(ready[name].title, '', name);
    }
    assert.deepEqual(ready.server, { text: 'Connected', tone: 'success' });
  });

  it('keeps the Load Model label in step with the model badge', () => {
    const cases = [
      [{ health: READY_HEALTH }, 'Not loaded', 'Load Model', false],
      [{ modelLoadInFlight: true }, 'Loading…', 'Loading Model…', true],
      [{ health: { ...READY_HEALTH, loadingInProgress: true } }, 'Loading…', 'Loading Model…', true],
      [{ health: { ...READY_HEALTH, modelLoaded: true }, modelLoadInFlight: true }, 'Loaded', 'Model Loaded ✓', true],
      [{ health: { reachable: false } }, 'Unknown', 'Load Model', false]
    ];
    for (const [overrides, badge, label, disabled] of cases) {
      const controls = state(overrides);
      assert.equal(controls.model.text, badge, JSON.stringify(overrides));
      assert.equal(controls.loadModel.label, label, JSON.stringify(overrides));
      assert.equal(controls.loadModel.disabled, disabled, JSON.stringify(overrides));
    }
    assert.equal(state({ health: { ...READY_HEALTH, modelLoaded: true } }).loadModel.loaded, true);
  });

  it('shows Cancel Load only while a load runs, and once while the cancel is on its way', () => {
    for (const overrides of [{}, { health: { ...READY_HEALTH, modelLoaded: true } }, { backendState: 'exited', modelLoadInFlight: true }]) {
      const idle = state(overrides).cancelModelLoad;
      assert.equal(idle.visible, false, JSON.stringify(overrides));
      assert.equal(idle.disabled, true, JSON.stringify(overrides));
    }
    for (const overrides of [{ modelLoadInFlight: true }, { health: { ...READY_HEALTH, loadingInProgress: true } }]) {
      const loading = state(overrides).cancelModelLoad;
      assert.deepEqual([loading.visible, loading.disabled, loading.label], [true, false, 'Cancel Load'], JSON.stringify(overrides));
    }
    const canceling = state({ modelLoadInFlight: true, modelLoadCancelRequested: true }).cancelModelLoad;
    assert.deepEqual([canceling.visible, canceling.disabled, canceling.label], [true, true, 'Canceling…']);
  });

  it('keeps Run OCR clickable while the model loads, and shows the waiting state once clicked', () => {
    const loading = state({ modelLoadInFlight: true });
    assert.equal(loading.ocr.disabled, false);
    assert.equal(loading.ocr.label, 'Run OCR');

    const waiting = state({ modelLoadInFlight: true, ocrState: 'waiting-model' });
    assert.equal(waiting.ocr.disabled, true);
    assert.equal(waiting.ocr.label, 'Waiting for model…');
    assert.equal(waiting.selectInput.disabled, true);
    assert.equal(waiting.clearInput.disabled, true);
    assert.equal(waiting.processQueue.disabled, true);
  });

  it('needs an input for Run OCR and keeps single runs and the queue apart', () => {
    assert.equal(state({ hasInput: false }).ocr.disabled, true);
    assert.match(state({ hasInput: false }).ocr.title, /Select an image or PDF/);
    const queueRunning = state({ queue: { ...IDLE_QUEUE, active: true }, queueRunInFlight: true });
    assert.equal(queueRunning.ocr.disabled, true);
    assert.equal(queueRunning.addFiles.disabled, true);
    assert.equal(queueRunning.processQueue.label, 'Processing…');
    assert.equal(queueRunning.cancelQueue.disabled, false);
    assert.equal(queueRunning.pauseQueue.disabled, false);
    assert.equal(queueRunning.clearQueue.disabled, true);
  });

  it('enables queue actions from the queue state', () => {
    assert.equal(state({ queue: { ...IDLE_QUEUE, pending: 0 } }).processQueue.disabled, true);
    assert.equal(state({ queue: { ...IDLE_QUEUE, total: 0, pending: 0 } }).clearQueue.disabled, true);
    assert.equal(state({ queue: { ...IDLE_QUEUE, canRetryFailed: true } }).retryFailed.disabled, false);
    const paused = state({ queue: { ...IDLE_QUEUE, active: true, paused: true } });
    assert.deepEqual([paused.pauseQueue.visible, paused.resumeQueue.visible, paused.resumeQueue.disabled], [false, true, false]);
  });
});
