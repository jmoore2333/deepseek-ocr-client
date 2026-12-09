'use strict';

// Hardware detection for first-run setup: which runtime target (and so which
// hash lock) this machine needs, decided once per launch.
//
// NVIDIA GPUs are queried with nvidia-smi asynchronously and with a hard
// timeout: a wedged driver must never freeze the app, and a timeout or failure
// yields status 'unknown' (setup then keeps the previously installed target)
// instead of being mistaken for "no GPU". Drivers older than R510 reject the
// compute_cap field, so a failed query is retried without it; a newer driver
// that still yields no compute capability is 'unknown' as well, because the
// GPU could be a Blackwell on a working cu128 runtime.
//
// With several GPUs the target follows the highest compute capability, and
// that GPU is pinned as CUDA device 0 by UUID (cudaDevicePin).
//
// CUDA variant by compute capability and driver (thresholds in runtime.json):
//   cc 6.0-9.x (Pascal..Hopper/Ada)   -> cu124 (torch 2.6.0), driver R525+
//   cc 10.x-12.x (Blackwell, RTX 50)  -> cu128 (torch 2.7.1), driver R570+
// CUDA 12.8 builds dropped Pascal and Volta, so pre-Turing GPUs always stay on
// cu124. cc < 6.0 is refused before any download: the cu124 runtime still runs
// on Maxwell (5.x), but the backend refuses to load the model there
// (ocr_server.MIN_CUDA_COMPUTE_CAPABILITY), and Kepler (< 5.0) has no build.

const { spawn } = require('child_process');
const path = require('path');
const { compareDottedVersions, listTargets } = require('./runtime-manifest');
const { describeSupportedSystems, evaluatePlatformSupport, UNSUPPORTED_HARDWARE } = require('./platform-support');

const NVIDIA_SMI_TIMEOUT_MS = 10000;
// uuid: CUDA_VISIBLE_DEVICES accepts it, independent of CUDA's device order.
const PRIMARY_QUERY = ['--query-gpu=name,driver_version,compute_cap,uuid', '--format=csv,noheader,nounits'];
// For drivers that do not know the compute_cap field (older than R510).
const FALLBACK_QUERY = ['--query-gpu=name,driver_version,uuid', '--format=csv,noheader,nounits'];
// The first driver branch whose nvidia-smi reports compute_cap. A newer driver
// that does not report it had a transient failure (or a virtual GPU hides it),
// so the GPU may well be a Blackwell that needs the cu128 runtime.
const COMPUTE_CAP_QUERY_MIN_DRIVER = '510';
const GPU_UUID_PATTERN = /^(GPU|MIG)-[0-9A-Fa-f-]+$/;

// Only fully qualified folders: on Windows 'C:\\x' or '\\\\server\\share\\x', not
// drive-relative '\\x' or 'C:x'; elsewhere any absolute path.
function isQualifiedDir(entry, platform) {
  return platform === 'win32' ? /^(?:[A-Za-z]:[\\/]|\\\\[^\\/])/.test(entry) : path.posix.isAbsolute(entry);
}

function readPathVariable(env, platform) {
  if (platform !== 'win32') {
    return env.PATH || '';
  }
  // Windows variable names are case-insensitive ('Path' is the usual spelling).
  const key = Object.keys(env).find((name) => name.toUpperCase() === 'PATH');
  return key ? env[key] || '' : '';
}

/**
 * nvidia-smi locations to try, every one an absolute path: where the drivers
 * install it first, then the absolute folders on PATH, resolved here. A bare
 * 'nvidia-smi' is never spawned: Windows would look in the current directory
 * before PATH, so a planted nvidia-smi.exe there could run.
 */
function nvidiaSmiCandidates({ platform, env = {} }) {
  const win = platform === 'win32';
  const pathApi = win ? path.win32 : path.posix;
  const executable = win ? 'nvidia-smi.exe' : 'nvidia-smi';
  const known = [];
  if (win) {
    const systemRoot = env.SystemRoot || env.SYSTEMROOT || 'C:\\Windows';
    const programFiles = env.ProgramW6432 || env.ProgramFiles || 'C:\\Program Files';
    known.push(
      path.win32.join(systemRoot, 'System32', 'nvidia-smi.exe'),
      path.win32.join(programFiles, 'NVIDIA Corporation', 'NVSMI', 'nvidia-smi.exe')
    );
  } else {
    known.push('/usr/bin/nvidia-smi', '/usr/local/bin/nvidia-smi');
  }
  const fromPath = readPathVariable(env, platform)
    .split(win ? ';' : ':')
    .map((entry) => entry.trim().replace(/^"(.*)"$/, '$1'))
    .filter((entry) => entry && isQualifiedDir(entry, platform))
    .map((dir) => pathApi.join(dir, executable));
  const seen = new Set();
  return [...known, ...fromPath].filter((candidate) => {
    if (!isQualifiedDir(candidate, platform)) {
      return false;
    }
    const key = win ? candidate.toLowerCase() : candidate;
    if (seen.has(key)) {
      return false;
    }
    seen.add(key);
    return true;
  });
}

/**
 * Run a command and resolve { status: 'ok'|'not_found'|'failed'|'timeout', code, stdout, stderr }.
 * Never rejects. The timer resolves even when the child cannot be killed (a
 * process stuck in driver I/O keeps its pipes open and never emits 'close').
 */
function runWithTimeout(command, args, { spawnFn = spawn, timeoutMs = NVIDIA_SMI_TIMEOUT_MS, env, cwd } = {}) {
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
      child = spawnFn(command, args, { windowsHide: true, env, cwd, stdio: ['ignore', 'pipe', 'pipe'] });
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
    const [name, driverVersion] = fields;
    const computeCap = withComputeCap ? fields[2] : null;
    const uuid = fields[withComputeCap ? 3 : 2];
    const validDriver = /^\d+(\.\d+)*$/.test(driverVersion || '');
    const validCc = withComputeCap && /^\d+\.\d+$/.test(computeCap || '');
    if (!name || !validDriver) {
      continue;
    }
    gpus.push({
      name,
      driverVersion,
      computeCapability: validCc ? computeCap : null,
      uuid: GPU_UUID_PATTERN.test(uuid || '') ? uuid : null
    });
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
    // A trusted working directory: the executable's own folder, never the app's.
    const cwd = (platform === 'win32' ? path.win32 : path.posix).dirname(command);
    const primary = await runWithTimeout(command, PRIMARY_QUERY, { spawnFn, timeoutMs, env, cwd });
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
    const fallback = await runWithTimeout(command, FALLBACK_QUERY, { spawnFn, timeoutMs, env, cwd });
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
 *   { status: 'supported', target, gpu, gpuCount, warnings },
 *   an unsupported result, or
 *   { status: 'unknown', reason: 'compute_capability_unknown', gpu, gpuCount, fallbackTarget, detail, message }
 *     when a driver that should report the compute capability did not: setup
 *     then keeps an installed runtime's target (switching a working cu128
 *     runtime to cu124 on a detection glitch would break it) and only uses
 *     fallbackTarget (the lowest target, or null if the driver is too old for
 *     it) on a first install.
 */
function selectCudaTarget({ gpus, manifest, platform, arch }) {
  const targets = listTargets(manifest, { platform, arch })
    .filter((target) => target.runtime_backend === 'torch')
    .sort((a, b) => compareDottedVersions(a.min_compute_capability, b.min_compute_capability));
  if (targets.length === 0 || gpus.length === 0) {
    return unsupportedResult('no_nvidia_gpu', 'No NVIDIA GPU was found.', manifest);
  }
  const gpu = pickPrimaryGpu(gpus);
  const gpuCount = gpus.length;
  const warnings = [];
  let target;
  if (gpu.computeCapability === null) {
    const lowest = targets[0];
    if (compareDottedVersions(gpu.driverVersion, COMPUTE_CAP_QUERY_MIN_DRIVER) >= 0) {
      const detail = `nvidia-smi did not report the compute capability of ${gpu.name} (driver ${gpu.driverVersion})`;
      return {
        status: 'unknown',
        reason: 'compute_capability_unknown',
        gpu,
        gpuCount,
        fallbackTarget: compareDottedVersions(gpu.driverVersion, lowest.min_driver_version) >= 0 ? lowest : null,
        detail,
        message: `The NVIDIA GPU could not be identified (${detail}).`
      };
    }
    // Drivers older than R510 cannot report it at all. Such a GPU cannot run
    // the Blackwell runtime (driver R570+), so the lowest target applies; its
    // driver check decides.
    target = lowest;
    warnings.push(`The compute capability of ${gpu.name} could not be read (driver ${gpu.driverVersion}).`);
  } else {
    const lowest = targets[0];
    const highest = targets[targets.length - 1];
    if (compareDottedVersions(gpu.computeCapability, lowest.min_compute_capability) < 0) {
      return unsupportedResult(
        'gpu_too_old',
        `${gpu.name} (compute capability ${gpu.computeCapability}) is too old: DeepSeek OCR needs compute capability ${lowest.min_compute_capability} or higher.`,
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
  return { status: 'supported', target, gpu, gpuCount, warnings };
}

/**
 * The CUDA_VISIBLE_DEVICES value that makes the GPU the runtime target was
 * chosen for CUDA device 0, or null when nothing needs pinning.
 *
 * Verification and the backend use device 0, which CUDA picks by its own
 * order (fastest first, or PCI order with CUDA_DEVICE_ORDER=PCI_BUS_ID), not
 * necessarily the GPU the target was chosen for: with a Blackwell next to a
 * pre-Turing GPU, cu128 has no kernels for the older one. So with several
 * GPUs, the chosen one is pinned by UUID (independent of device order). A
 * CUDA_VISIBLE_DEVICES the user set is left alone.
 */
function cudaDevicePin({ hardware, env = {} }) {
  if (!hardware || !hardware.gpu || !hardware.gpu.uuid || !(hardware.gpuCount > 1)) {
    return null;
  }
  const userSet = Object.keys(env).some((key) => key.toUpperCase() === 'CUDA_VISIBLE_DEVICES');
  return userSet ? null : hardware.gpu.uuid;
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
  COMPUTE_CAP_QUERY_MIN_DRIVER,
  FALLBACK_QUERY,
  NVIDIA_SMI_TIMEOUT_MS,
  PRIMARY_QUERY,
  archListSupports,
  cudaDevicePin,
  detectHardwareTarget,
  nvidiaSmiCandidates,
  parseNvidiaSmiCsv,
  pickPrimaryGpu,
  queryNvidiaGpus,
  runWithTimeout,
  selectCudaTarget
};
