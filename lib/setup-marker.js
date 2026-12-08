'use strict';

// The setup marker (<python_env>/.setup-complete.json) records what the managed
// venv was installed from. It is keyed on the install spec, never on the app
// version, so an app update alone does not touch a working runtime:
//   lock hash + runtime target  -> `uv pip sync` in place when they change
//   pinned Python version       -> rebuild into venv.new, swap after verification
//   uv version                  -> re-sync (a no-op install) and re-verify
// A venv that does not start, or runs another Python, is rebuilt whatever the
// marker says; a working venv without a usable marker (lost, from 2.0.x, or
// removed when python_env was moved) is synced in place instead of rebuilt.

const SETUP_MARKER_SCHEMA = 2;
const MARKER_STATUS_COMPLETE = 'complete';
const MARKER_STATUS_SYNCING = 'syncing';
// Set when the backend cannot import its packages although setup completed
// (files removed by antivirus or by hand), or when an in-place update did not
// verify: the next setup rebuilds from the uv cache, because `uv pip sync`
// only checks package metadata.
const MARKER_STATUS_NEEDS_REPAIR = 'needs_repair';

function buildInstallSpec({ target, lockFile, lockHash, pythonVersion, uvVersion }) {
  return {
    gpu_target: target.id,
    runtime_backend: target.runtime_backend,
    lock_file: lockFile,
    lock_hash: lockHash,
    python_version: pythonVersion,
    uv_version: uvVersion
  };
}

/**
 * Decide what setup has to do.
 *   marker: parsed marker or null
 *   spec:   buildInstallSpec(...) for this launch
 *   venv:   { ok, pythonVersion } from running the venv's interpreter
 * Returns { action: 'reuse'|'sync'|'rebuild', reason }.
 */
function decideSetupAction({ marker, spec, venv }) {
  if (!venv || !venv.ok) {
    return { action: 'rebuild', reason: venv && venv.exists ? 'the virtual environment does not start' : 'no virtual environment yet' };
  }
  if (venv.pythonVersion !== spec.python_version) {
    return {
      action: 'rebuild',
      reason: `Python ${venv.pythonVersion || 'unknown'} differs from the pinned ${spec.python_version}`
    };
  }
  if (!marker || marker.schema !== SETUP_MARKER_SCHEMA) {
    return { action: 'sync', reason: 'existing environment without a current setup record' };
  }
  if (marker.status === MARKER_STATUS_NEEDS_REPAIR) {
    return { action: 'rebuild', reason: 'the installed runtime did not work' };
  }
  if (marker.status !== MARKER_STATUS_COMPLETE) {
    return { action: 'sync', reason: 'the previous update did not finish' };
  }
  if (marker.gpu_target !== spec.gpu_target) {
    return { action: 'sync', reason: `runtime target changed (${marker.gpu_target} -> ${spec.gpu_target})` };
  }
  if (marker.lock_hash !== spec.lock_hash) {
    return { action: 'sync', reason: 'the dependency lock changed' };
  }
  if (marker.uv_version !== spec.uv_version) {
    return { action: 'sync', reason: `uv changed (${marker.uv_version} -> ${spec.uv_version})` };
  }
  return { action: 'reuse', reason: 'up to date' };
}

function buildSetupMarker({
  spec,
  status,
  hardware = null,
  verification = null,
  appVersion = null,
  pythonExecutable = null,
  repairedLockHash = null,
  updatedAt
}) {
  const gpu = hardware && hardware.gpu ? hardware.gpu : null;
  return {
    schema: SETUP_MARKER_SCHEMA,
    status,
    ...spec,
    gpu_display: hardware && hardware.displayName ? hardware.displayName : spec.gpu_target,
    gpu_name: gpu ? gpu.name : null,
    driver_version: gpu ? gpu.driverVersion : null,
    compute_capability: gpu ? gpu.computeCapability : null,
    verification,
    // Set when this runtime was rebuilt to repair one that did not work: a
    // backend import failure then does not trigger another rebuild for the
    // same lock (lib/runtime-setup.js markRuntimeForRepair).
    repaired_lock_hash: repairedLockHash,
    // Informational only: the app version never invalidates the runtime.
    app_version: appVersion,
    python_executable: pythonExecutable,
    updated_at: updatedAt
  };
}

/**
 * The runtime target a previous setup detected (also from a 2.0.x marker),
 * for when GPU detection fails this launch: keep the installed target instead
 * of switching to another one.
 */
function previousTargetId(marker) {
  return marker && typeof marker.gpu_target === 'string' && marker.gpu_target ? marker.gpu_target : null;
}

module.exports = {
  MARKER_STATUS_COMPLETE,
  MARKER_STATUS_NEEDS_REPAIR,
  MARKER_STATUS_SYNCING,
  SETUP_MARKER_SCHEMA,
  buildInstallSpec,
  buildSetupMarker,
  decideSetupAction,
  previousTargetId
};
