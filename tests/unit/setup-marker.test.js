'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');

const {
  MARKER_STATUS_COMPLETE,
  MARKER_STATUS_NEEDS_REPAIR,
  MARKER_STATUS_SYNCING,
  SETUP_MARKER_SCHEMA,
  buildInstallSpec,
  buildSetupMarker,
  decideSetupAction,
  previousTargetId
} = require('../../lib/setup-marker');

const target = { id: 'mlx', runtime_backend: 'mlx' };
const spec = buildInstallSpec({
  target,
  lockFile: 'locks/mlx-macos-arm64.txt',
  lockHash: 'aaa',
  pythonVersion: '3.11.18',
  uvVersion: '0.13.13'
});
const healthyVenv = { exists: true, ok: true, pythonVersion: '3.11.18' };

function marker(overrides = {}) {
  return { ...buildSetupMarker({ spec, status: MARKER_STATUS_COMPLETE, appVersion: '2.1.0', updatedAt: 'now' }), ...overrides };
}

test('an up-to-date marker reuses the environment', () => {
  assert.deepEqual(decideSetupAction({ marker: marker(), spec, venv: healthyVenv }), { action: 'reuse', reason: 'up to date' });
});

test('an app version bump alone does not touch the runtime', () => {
  const fromOlderApp = marker({ app_version: '2.0.2' });
  assert.equal(decideSetupAction({ marker: fromOlderApp, spec, venv: healthyVenv }).action, 'reuse');
});

test('a changed lock, target or uv syncs in place', () => {
  assert.equal(decideSetupAction({ marker: marker({ lock_hash: 'old' }), spec, venv: healthyVenv }).action, 'sync');
  assert.equal(decideSetupAction({ marker: marker({ gpu_target: 'cuda-cu124' }), spec, venv: healthyVenv }).action, 'sync');
  assert.equal(decideSetupAction({ marker: marker({ uv_version: '0.6.6' }), spec, venv: healthyVenv }).action, 'sync');
});

test('a working environment without a usable marker is synced in place, not rebuilt', () => {
  // Deleted after the Phase-0 python_env move, or lost.
  assert.equal(decideSetupAction({ marker: null, spec, venv: healthyVenv }).action, 'sync');
  // Written by 2.0.x (no schema, keyed on app version + requirements.txt).
  const legacy = { app_version: '2.0.2', requirements_hash: 'x', gpu_target: 'mlx' };
  assert.equal(decideSetupAction({ marker: legacy, spec, venv: healthyVenv }).action, 'sync');
  // An update that was interrupted while syncing.
  assert.equal(decideSetupAction({ marker: marker({ status: MARKER_STATUS_SYNCING }), spec, venv: healthyVenv }).action, 'sync');
});

test('a missing or broken environment, or another Python, is rebuilt', () => {
  assert.equal(decideSetupAction({ marker: marker(), spec, venv: { exists: false, ok: false } }).action, 'rebuild');
  const broken = decideSetupAction({ marker: marker(), spec, venv: { exists: true, ok: false } });
  assert.deepEqual(broken, { action: 'rebuild', reason: 'the virtual environment does not start' });
  const oldPython = decideSetupAction({ marker: null, spec, venv: { exists: true, ok: true, pythonVersion: '3.11.11' } });
  assert.equal(oldPython.action, 'rebuild');
  assert.match(oldPython.reason, /3\.11\.11 differs from the pinned 3\.11\.18/);
});

test('buildSetupMarker records the install spec, hardware and verification', () => {
  const written = buildSetupMarker({
    spec,
    status: MARKER_STATUS_COMPLETE,
    hardware: { displayName: 'RTX 4090 (CUDA 12.4)', gpu: { name: 'RTX 4090', driverVersion: '560.35', computeCapability: '8.9' } },
    verification: { torch: '2.6.0+cu124' },
    appVersion: '2.1.0',
    pythonExecutable: '/x/venv/bin/python',
    updatedAt: '2026-12-08T00:00:00.000Z'
  });
  assert.equal(written.schema, SETUP_MARKER_SCHEMA);
  assert.equal(written.lock_hash, 'aaa');
  assert.equal(written.gpu_target, 'mlx');
  assert.equal(written.compute_capability, '8.9');
  assert.equal(written.gpu_display, 'RTX 4090 (CUDA 12.4)');
  assert.deepEqual(written.verification, { torch: '2.6.0+cu124' });
});

test('previousTargetId returns the target a previous setup detected', () => {
  assert.equal(previousTargetId(marker()), 'mlx');
  assert.equal(previousTargetId(marker({ status: MARKER_STATUS_SYNCING, gpu_target: 'cuda-cu128' })), 'cuda-cu128');
  assert.equal(previousTargetId({ gpu_target: 'cuda-cu124', app_version: '2.0.2' }), 'cuda-cu124');
  assert.equal(previousTargetId({ app_version: '2.0.2' }), null);
  assert.equal(previousTargetId(null), null);
});

test('a runtime the backend could not import from is rebuilt', () => {
  const decision = decideSetupAction({ marker: marker({ status: MARKER_STATUS_NEEDS_REPAIR }), spec, venv: healthyVenv });
  assert.deepEqual(decision, { action: 'rebuild', reason: 'the OCR backend could not load its packages' });
});
