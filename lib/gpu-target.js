'use strict';

// Hardware detection for first-run setup: which runtime target (and so which
// hash lock) this machine needs, decided once per launch.
//
// NVIDIA GPUs are queried with nvidia-smi asynchronously and with a hard
// timeout: a wedged driver must never freeze the app, and a timeout or failure
// yields status 'unknown' (setup then keeps the previously installed target)
// instead of being mistaken for "no GPU". Drivers older than R510 reject the
// compute_cap field, so a failed query is retried without it.
//
// CUDA variant by compute capability and driver (thresholds in runtime.json):
//   cc 5.0-9.x (Maxwell..Hopper/Ada)  -> cu124 (torch 2.6.0), driver R525+
//   cc 10.x-12.x (Blackwell, RTX 50)  -> cu128 (torch 2.7.1), driver R570+
// CUDA 12.8 builds dropped Maxwell, Pascal and Volta, so pre-Turing GPUs always
// stay on cu124; cc < 5.0 (Kepler) has no current PyTorch build at all.

const { spawn } = require('child_process');
const path = require('path');
const { compareDottedVersions, listTargets } = require('./runtime-manifest');
const { describeSupportedSystems, evaluatePlatformSupport, UNSUPPORTED_HARDWARE } = require('./platform-support');

const NVIDIA_SMI_TIMEOUT_MS = 10000;
const PRIMARY_QUERY = ['--query-gpu=name,driver_version,compute_cap', '--format=csv,noheader,nounits'];
// For drivers that do not know the compute_cap field (older than R510).
const FALLBACK_QUERY = ['--query-gpu=name,driver_version', '--format=csv,noheader,nounits'];

/** nvidia-smi locations to try: PATH first, then where drivers install it. */
function nvidiaSmiCandidates({ platform, env = {} }) {
  if (platform === 'win32') {
    const systemRoot = env.SystemRoot || env.SYSTEMROOT || 'C:\\Windows';
    const programFiles = env.ProgramW6432 || env.ProgramFiles || 'C:\\Program Files';
    return [
      'nvidia-smi',
      path.win32.join(systemRoot, 'System32', 'nvidia-smi.exe'),
      path.win32.join(programFiles, 'NVIDIA Corporation', 'NVSMI', 'nvidia-smi.exe')
    ];
  }
  return ['nvidia-smi', '/usr/bin/nvidia-smi', '/usr/local/bin/nvidia-smi'];
}

/**
 * Run a command and resolve { status: 'ok'|'not_found'|'failed'|'timeout', code, stdout, stderr }.
 * Never rejects. The timer resolves even when the child cannot be killed (a
 * process stuck in driver I/O keeps its pipes open and never emits 'close').
 */
function runWithTimeout(command, args, { spawnFn = spawn, timeoutMs = NVIDIA_SMI_TIMEOUT_MS, env } = {}) {
  return new Promise((resolve) => {
    let settled = false;
    let stdout = '';
    let stderr = '';
    let child;
    const finish = (result) => {
      if (settled) {
        return;
      }
      settled = true;
      clearTimeout(timer);
      resolve({ stdout, stderr, code: null, ...result });
    };
    const timer = setTimeout(() => {
      try {
        child.kill('SIGKILL');
      } catch (error) {
        // Already gone, or not killable: the result is 'timeout' either way.
      }
      if (child && typeof child.unref === 'function') {
        child.unref();
      }
      finish({ status: 'timeout' });
    }, timeoutMs);
    try {
      child = spawnFn(command, args, { windowsHide: true, env, stdio: ['ignore', 'pipe', 'pipe'] });
    } catch (error) {
      finish({ status: error.code === 'ENOENT' ? 'not_found' : 'failed', error: error.message });
      return;
    }
    if (child.stdout) {
      child.stdout.setEncoding('utf8');
      child.stdout.on('data', (chunk) => { stdout += chunk; });
    }
    if (child.stderr) {
      child.stderr.setEncoding('utf8');
      child.stderr.on('data', (chunk) => { stderr += chunk; });
    }
    child.on('error', (error) => {
      finish({ status: error.code === 'ENOENT' ? 'not_found' : 'failed', error: error.message });
    });
    child.on('close', (code) => {
      finish({ status: code === 0 ? 'ok' : 'failed', code });
    });
  });
}

/** Parse `nvidia-smi --format=csv,noheader,nounits` rows. */
function parseNvidiaSmiCsv(stdout, { withComputeCap }) {
  const gpus = [];
  for (const rawLine of String(stdout || '').split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) {
      continue;
    }
    const fields = line.split(',').map((value) => value.trim());
    const [name, driverVersion, computeCap] = fields;
    const validDriver = /^\d+(\.\d+)*$/.test(driverVersion || '');
    const validCc = withComputeCap && /^\d+\.\d+$/.test(computeCap || '');
    if (!name || !validDriver) {
      continue;
    }
    gpus.push({ name, driverVersion, computeCapability: validCc ? computeCap : null });
  }
  return gpus;
}

function shortDetail(result) {
  const text = (result.stderr || result.stdout || result.error || '').trim().split(/\r?\n/).filter(Boolean).pop() || '';
  const codePart = result.code !== null && result.code !== undefined ? `exit code ${result.code}` : result.status;
  return text ? `${codePart}: ${text.slice(0, 300)}` : codePart;
}

/**
 * Query the NVIDIA GPUs. Resolves { status, gpus, detail, usedFallbackQuery }:
 *   ok        - at least one GPU listed
 *   not_found - no nvidia-smi anywhere (no NVIDIA driver installed)
 *   failed    - nvidia-smi exists but failed (driver not loaded, no GPU, ...)
 *   timeout   - nvidia-smi did not answer in time
 */
async function queryNvidiaGpus({ platform, env = process.env, spawnFn = spawn, timeoutMs = NVIDIA_SMI_TIMEOUT_MS } = {}) {
  let lastFailure = null;
  for (const command of nvidiaSmiCandidates({ platform, env })) {
    const primary = await runWithTimeout(command, PRIMARY_QUERY, { spawnFn, timeoutMs, env });
    if (primary.status === 'not_found') {
      continue;
    }
    if (primary.status === 'timeout') {
      return { status: 'timeout', gpus: [], detail: `${command} did not answer within ${Math.round(timeoutMs / 1000)} s` };
    }
    if (primary.status === 'ok') {
      const gpus = parseNvidiaSmiCsv(primary.stdout, { withComputeCap: true });
      if (gpus.length > 0) {
        return { status: 'ok', gpus, detail: null, usedFallbackQuery: false };
      }
    }
    const fallback = await runWithTimeout(command, FALLBACK_QUERY, { spawnFn, timeoutMs, env });
    if (fallback.status === 'timeout') {
      return { status: 'timeout', gpus: [], detail: `${command} did not answer within ${Math.round(timeoutMs / 1000)} s` };
    }
    if (fallback.status === 'ok') {
      const gpus = parseNvidiaSmiCsv(fallback.stdout, { withComputeCap: false });
      if (gpus.length > 0) {
        return { status: 'ok', gpus, detail: null, usedFallbackQuery: true };
      }
    }
    lastFailure = `${command} failed (${shortDetail(primary.status === 'ok' ? fallback : primary)})`;
    break;
  }
  if (lastFailure) {
    return { status: 'failed', gpus: [], detail: lastFailure };
  }
  return { status: 'not_found', gpus: [], detail: 'nvidia-smi was not found (no NVIDIA driver installed)' };
}

/** The GPU CUDA will most likely use first: the highest compute capability. */
function pickPrimaryGpu(gpus) {
  return gpus.reduce((best, gpu) => {
    if (!best) {
      return gpu;
    }
    if (gpu.computeCapability === null) {
      return best;
    }
    if (best.computeCapability === null || compareDottedVersions(gpu.computeCapability, best.computeCapability) > 0) {
      return gpu;
    }
    return best;
  }, null);
}

function unsupportedResult(reason, summary, manifest) {
  return {
    status: 'unsupported',
    code: UNSUPPORTED_HARDWARE,
    reason,
    message: `${summary} ${describeSupportedSystems(manifest)}`
  };
}

/**
 * Map the detected GPUs to a CUDA runtime target. Returns
 * { status: 'supported', target, gpu, warnings } or an unsupported result.
 */
function selectCudaTarget({ gpus, manifest, platform, arch }) {
  const targets = listTargets(manifest, { platform, arch })
    .filter((target) => target.runtime_backend === 'torch')
    .sort((a, b) => compareDottedVersions(a.min_compute_capability, b.min_compute_capability));
  if (targets.length === 0 || gpus.length === 0) {
    return unsupportedResult('no_nvidia_gpu', 'No NVIDIA GPU was found.', manifest);
  }
  const gpu = pickPrimaryGpu(gpus);
  const warnings = [];
  let target;
  if (gpu.computeCapability === null) {
    // Only drivers older than R510 lack the compute_cap field. Such a GPU is
    // not a Blackwell, so the lowest target applies; its driver check decides.
    target = targets[0];
    warnings.push(`The compute capability of ${gpu.name} could not be read (driver ${gpu.driverVersion}).`);
  } else {
    const lowest = targets[0];
    const highest = targets[targets.length - 1];
    if (compareDottedVersions(gpu.computeCapability, lowest.min_compute_capability) < 0) {
      return unsupportedResult(
        'gpu_too_old',
        `${gpu.name} (compute capability ${gpu.computeCapability}) is too old: current PyTorch builds need compute capability ${lowest.min_compute_capability} or higher.`,
        manifest
      );
    }
    target = targets.find((candidate) =>
      compareDottedVersions(gpu.computeCapability, candidate.min_compute_capability) >= 0 &&
      compareDottedVersions(gpu.computeCapability, candidate.max_compute_capability) < 0);
    if (!target) {
      return unsupportedResult(
        'gpu_too_new',
        `${gpu.name} (compute capability ${gpu.computeCapability}) is newer than this version of DeepSeek OCR supports (up to ${highest.max_compute_capability} exclusive). Check for an app update.`,
        manifest
      );
    }
  }
  if (compareDottedVersions(gpu.driverVersion, target.min_driver_version) < 0) {
    return unsupportedResult(
      'driver_too_old',
      `NVIDIA driver ${gpu.driverVersion} is too old for ${gpu.name}: the ${target.display_name} runtime needs driver ${target.min_driver_version} or newer. Update the driver (https://www.nvidia.com/drivers) and restart DeepSeek OCR.`,
      manifest
    );
  }
  if (gpus.length > 1) {
    warnings.push(`${gpus.length} NVIDIA GPUs found; the runtime is chosen for ${gpu.name}.`);
  }
  return { status: 'supported', target, gpu, warnings };
}

/**
 * Full hardware decision for setup. Resolves one of
 *   { status: 'supported', target, gpu, displayName, warnings }
 *   { status: 'unsupported', code: 'unsupported_hardware', reason, message }
 *   { status: 'unknown', detail, message }  (GPU query failed or timed out)
 * `queryGpus` is injectable for tests.
 */
async function detectHardwareTarget({
  platform,
  arch,
  osRelease,
  runningUnderTranslation = false,
  manifest,
  queryGpus = (options) => queryNvidiaGpus(options),
  env = process.env
}) {
  const platformSupport = evaluatePlatformSupport({ platform, arch, osRelease, runningUnderTranslation, manifest });
  if (!platformSupport.supported) {
    return { status: 'unsupported', code: platformSupport.code, reason: platformSupport.reason, message: platformSupport.message };
  }
  const targets = listTargets(manifest, { platform, arch });
  if (platformSupport.runtimeBackend === 'mlx') {
    const target = targets.find((candidate) => candidate.runtime_backend === 'mlx');
    return { status: 'supported', target, gpu: null, displayName: target.display_name, warnings: [] };
  }

  const query = await queryGpus({ platform, env });
  if (query.status === 'not_found') {
    return unsupportedResult(
      'no_nvidia_gpu',
      'No NVIDIA GPU or driver was found (nvidia-smi is missing). CPU-only PCs cannot run the OCR model.',
      manifest
    );
  }
  if (query.status !== 'ok') {
    return {
      status: 'unknown',
      detail: query.detail,
      message: `The NVIDIA GPU could not be queried (${query.detail}).`
    };
  }
  const selection = selectCudaTarget({ gpus: query.gpus, manifest, platform, arch });
  if (selection.status !== 'supported') {
    return selection;
  }
  return {
    ...selection,
    displayName: `${selection.gpu.name} (${selection.target.display_name})`
  };
}

/**
 * Does a torch build's arch list (e.g. ['sm_50', 'sm_86', 'sm_90']) have
 * kernels for compute capability `cc`? CUDA cubins run on the same major
 * version with an equal or higher minor version; PTX (compute_XY) JIT-compiles
 * for any newer GPU.
 */
function archListSupports(archList, cc) {
  if (!Array.isArray(archList) || !cc) {
    return false;
  }
  const [major, minor] = String(cc).split('.').map((part) => Number.parseInt(part, 10));
  const ccValue = major * 10 + minor;
  return archList.some((entry) => {
    const match = /^(sm|compute)_(\d+)(\d)[a-z]?$/.exec(String(entry));
    if (!match) {
      return false;
    }
    const entryMajor = Number.parseInt(match[2], 10);
    const entryMinor = Number.parseInt(match[3], 10);
    if (match[1] === 'compute') {
      return entryMajor * 10 + entryMinor <= ccValue;
    }
    return entryMajor === major && entryMinor <= minor;
  });
}

module.exports = {
  FALLBACK_QUERY,
  NVIDIA_SMI_TIMEOUT_MS,
  PRIMARY_QUERY,
  archListSupports,
  detectHardwareTarget,
  nvidiaSmiCandidates,
  parseNvidiaSmiCsv,
  pickPrimaryGpu,
  queryNvidiaGpus,
  runWithTimeout,
  selectCudaTarget
};
