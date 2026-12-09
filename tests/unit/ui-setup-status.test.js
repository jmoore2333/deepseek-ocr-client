'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { describe, it } = require('node:test');

const { CANCELLABLE_SETUP_PHASES, SETUP_ERRORS, canCancelSetup, describeSetupError } = require('../../ui/setup-status');

const ROOT = path.join(__dirname, '..', '..');

describe('setup status', () => {
  it('offers Cancel Setup only while a setup step runs', () => {
    for (const phase of CANCELLABLE_SETUP_PHASES) {
      assert.equal(canCancelSetup({ phase, state: 'running' }), true, phase);
      assert.equal(canCancelSetup({ phase, state: 'error' }), false, phase);
    }
    for (const phase of ['booting', 'setup-ready', 'setup-complete', 'backend-launch', 'ready', 'error', undefined]) {
      assert.equal(canCancelSetup({ phase, state: 'running' }), false, String(phase));
    }
    assert.equal(canCancelSetup(null), false);
  });

  it('knows every phase main reports during setup', () => {
    const sources = ['main.js', 'lib/runtime-setup.js'].map((file) => fs.readFileSync(path.join(ROOT, file), 'utf-8')).join('\n');
    const reported = new Set([...sources.matchAll(/(?:onStatus|setStartupStatus)\('(setup-[a-z-]+)'/g)].map((match) => match[1]));
    for (const phase of reported) {
      assert.ok(CANCELLABLE_SETUP_PHASES.includes(phase) || ['setup-ready', 'setup-complete'].includes(phase), phase);
    }
  });

  it('explains every setup error code main can report', () => {
    const sources = ['lib/runtime-setup.js', 'lib/setup-process.js', 'lib/uv-env.js', 'lib/python-env.js', 'lib/platform-support.js']
      .map((file) => fs.readFileSync(path.join(ROOT, file), 'utf-8')).join('\n');
    const codes = new Set([
      ...[...sources.matchAll(/setupError\('([a-z_]+)'/g)].map((match) => match[1]),
      ...[...sources.matchAll(/code(?: =|:) '([a-z_]+)'/g)].map((match) => match[1])
    ]);
    assert.ok(codes.size >= 10, [...codes].join(', '));
    for (const code of codes) {
      assert.ok(Object.prototype.hasOwnProperty.call(SETUP_ERRORS, code), `no message for ${code}`);
    }
  });

  it('uses the setup\'s own hint, or a default one', () => {
    assert.deepEqual(describeSetupError({ state: 'error', code: 'tls_error', hint: 'Allow pypi.org in the proxy.' }), {
      code: 'tls_error',
      summary: 'Setup could not verify a secure connection.',
      hint: 'Allow pypi.org in the proxy.'
    });
    assert.match(describeSetupError({ code: 'setup_locked', hint: '' }).hint, /Restart OCR engine/);
    assert.equal(describeSetupError({ code: 1 }), null);
    assert.equal(describeSetupError({ code: 'something_else' }), null);
    assert.equal(describeSetupError(null), null);
  });

  it('says how to start setup again after a cancel', () => {
    const described = describeSetupError({ code: 'setup_cancelled', hint: 'Choose Restart OCR engine to start it again.' });
    assert.equal(described.summary, 'Setup was canceled.');
    assert.equal(described.hint, 'To start it again, choose Restart OCR engine.');
    // The button it names exists in the window.
    assert.match(fs.readFileSync(path.join(ROOT, 'index.html'), 'utf-8'), /id="restart-backend-btn"[^>]*>Restart OCR engine</);
  });
});
