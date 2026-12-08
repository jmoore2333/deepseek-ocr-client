'use strict';

const assert = require('node:assert/strict');
const { describe, it } = require('node:test');

const {
  ENDED_WITHOUT_RESULT,
  IDLE_POLLS_BEFORE_ENDED,
  describeLoadProgress,
  describeLoadStage,
  nextLoadStep
} = require('../../ui/model-load');

describe('model load progress', () => {
  it('describes each stage', () => {
    assert.equal(describeLoadStage({ stage: 'resolving' }), 'Checking the model files…');
    assert.equal(describeLoadStage({
      stage: 'downloading',
      download_bytes: 1288490188,
      download_total_bytes: 7084439552,
      download_files_done: 3,
      download_files_total: 12
    }), 'Downloading the model: 1.2 GB of 6.6 GB (3 of 12 files)');
    assert.equal(describeLoadStage({ stage: 'downloading', download_bytes: 1048576, download_total_bytes: null }),
      'Downloading the model: 1.0 MB');
    assert.equal(describeLoadStage({ stage: 'downloading' }), 'Downloading the model');
    assert.equal(describeLoadStage({ stage: 'loading_weights' }), 'Loading the model onto the GPU…');
    assert.equal(describeLoadStage({ stage: 'warmup', message: 'Warming up' }), 'Warming up');
    assert.equal(describeLoadStage(null), 'Preparing the model…');
  });

  it('puts the percent first, and says when a cancel was asked for', () => {
    assert.equal(describeLoadProgress({ stage: 'resolving', progress_percent: 1.4 }), 'Loading model 1%: Checking the model files…');
    assert.equal(describeLoadProgress({ progress_percent: 250 }), 'Loading model 100%: Preparing the model…');
    assert.equal(describeLoadProgress({ stage: 'resolving' }, { cancelRequested: true }), 'Canceling the model load…');
  });
});

describe('nextLoadStep', () => {
  const loading = { status: 'loading', stage: 'downloading' };
  const notLoaded = { modelLoaded: false, loadingInProgress: false };

  it('waits while the backend loads, with no time limit', () => {
    let idle = 0;
    for (let poll = 0; poll < 10000; poll += 1) {
      const step = nextLoadStep(loading, { modelLoaded: false, loadingInProgress: true }, idle);
      assert.equal(step.outcome, 'waiting');
      idle = step.idlePolls;
    }
  });

  it('ends when the model is loaded', () => {
    assert.equal(nextLoadStep({ status: 'loaded' }, null).outcome, 'loaded');
    assert.equal(nextLoadStep(null, { modelLoaded: true, loadingInProgress: false }).outcome, 'loaded');
    assert.equal(nextLoadStep({ status: 'processing' }, { modelLoaded: true }).outcome, 'loaded');
  });

  it('passes on the backend\'s error code and message', () => {
    assert.deepEqual(nextLoadStep({ status: 'error', error_code: 'download_failed', error: 'The download stalled.' }, notLoaded), {
      outcome: 'failed',
      error: 'The download stalled.',
      error_code: 'download_failed',
      idlePolls: 0
    });
    assert.deepEqual(nextLoadStep({ status: 'error', error_code: 'cancelled', error: 'Model loading was cancelled.' }, notLoaded).error_code,
      'cancelled');
    const bare = nextLoadStep({ status: 'error' }, notLoaded);
    assert.equal(bare.error_code, 'load_failed');
    assert.equal(bare.error, 'Model loading failed.');
  });

  it('gives up only after several idle answers with no load running', () => {
    let idle = 0;
    for (let poll = 1; poll < IDLE_POLLS_BEFORE_ENDED; poll += 1) {
      const step = nextLoadStep({ status: 'idle' }, notLoaded, idle);
      assert.equal(step.outcome, 'waiting', `poll ${poll}`);
      idle = step.idlePolls;
    }
    const ended = nextLoadStep({ status: 'idle' }, notLoaded, idle);
    assert.equal(ended.outcome, 'ended');
    assert.equal(ended.error, ENDED_WITHOUT_RESULT);
    assert.equal(ended.error_code, 'load_failed');
    // A load still running (or an unknown health state) resets the count.
    assert.equal(nextLoadStep({ status: 'idle' }, { modelLoaded: false, loadingInProgress: true }, idle).idlePolls, 0);
    assert.equal(nextLoadStep(null, null, idle).idlePolls, 0);
  });
});
