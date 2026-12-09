'use strict';

// First-run setup of the managed Python runtime (packaged app, or a dev run
// with DEEPSEEK_OCR_MANAGED_RUNTIME=1):
//
//   1. hardware decision (lib/gpu-target.js): unsupported machines stop here
//      with 'unsupported_hardware', before anything is downloaded;
//   2. the lock for the runtime target, the pinned uv and Python versions;
//   3. decide (lib/setup-marker.js): reuse / `uv pip sync` in place / rebuild;
//   4. rebuild = pinned CPython + relocatable venv in venv.new, sync, verify,
//      swap (the working venv is kept until the new one verified);
//   5. verify imports and versions, write the marker, clean up old Pythons
//      and a legacy <userData>/python_env.
//
// Everything runs through the bundled uv with --no-config and a hermetic
// environment (lib/uv-env.js), in child processes that Cancel can stop
// (lib/setup-process.js). Errors carry .code, .hint and .stage = 'setup'.

const crypto = require('crypto');
const fs = require('fs');
const path = require('path');

const { archListSupports, cudaDevicePin } = require('./gpu-target');
const { checkWindowsVcRuntime, describeMissingVcRuntime, describeSupportedSystems, UNSUPPORTED_HARDWARE } = require('./platform-support');
const {
  acquireSetupLock,
  buildVenvWithSwap,
  findStandalonePython,
  recoverInterruptedSwap,
  readInstalledVersions,
  reapOrphanedSetupChildren,
  removeLegacyPythonEnv,
  removeStalePythonInstalls
} = require('./python-env');
const { compareDottedVersions, findTarget, getLockPath, parseLockPins } = require('./runtime-manifest');
const { SetupCancelledError } = require('./setup-process');
const {
  MARKER_STATUS_COMPLETE,
  MARKER_STATUS_NEEDS_REPAIR,
  MARKER_STATUS_SYNCING,
  SETUP_MARKER_SCHEMA,
  buildInstallSpec,
  buildSetupMarker,
  decideSetupAction,
  previousTargetId
} = require('./setup-marker');
const { buildUvSetupEnv, classifySetupFailure, createUvProgressParser, getUvLinkMode, stripAnsi, uvGlobalArgs } = require('./uv-env');

const GIB = 1024 * 1024 * 1024;
const DISK_HEADROOM_BYTES = 0.5 * GIB;
// An in-place update that changes only small packages (transformers, certifi,
// ...): their wheels together stay well below this.
const SMALL_SYNC_BYTES = 0.5 * GIB;
// Packages big enough that changing one is close to a full download.
const LARGE_PACKAGE_PATTERN = /^(torch|torchvision|triton|nvidia-.+|mlx|mlx-metal)$/;
const VERIFY_MARKER = '@@DEEPSEEK_OCR_VERIFY@@';
const PROBE_TIMEOUT_MS = 60 * 1000;
const UV_VERSION_TIMEOUT_MS = 30 * 1000;
const PYTHON_INSTALL_TIMEOUT_MS = 20 * 60 * 1000;
const VENV_CREATE_TIMEOUT_MS = 5 * 60 * 1000;
// Importing torch the first time can take minutes on Windows (antivirus scans).
const VERIFY_TIMEOUT_MS = 10 * 60 * 1000;
const CACHE_PRUNE_TIMEOUT_MS = 5 * 60 * 1000;
const LOCK_REFRESH_MS = 60 * 1000;

// Verification failures that a fresh venv would not fix.
const REBUILD_WOULD_NOT_HELP = new Set(['setup_cancelled', UNSUPPORTED_HARDWARE, 'vcredist_missing']);

// Packages whose installed version verification compares with the lock.
const VERIFIED_PACKAGES = {
  mlx: ['transformers', 'certifi', 'mlx', 'mlx-vlm'],
  torch: ['transformers', 'certifi', 'torch', 'torchvision']
};

const VERIFY_SCRIPT = String.raw`
import importlib.metadata as metadata
import json
import sys

expect = json.loads(sys.argv[1])
report = {"python": "%d.%d.%d" % sys.version_info[:3], "packages": {}}
for name in expect["packages"]:
    try:
        report["packages"][name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        report["packages"][name] = None

# What backend/ocr_server.py and backend/mcp_server.py import (truststore:
# OS certificate store for the model download).
import certifi, flask, httpx, mcp, PIL, pypdf, pypdfium2, requests, truststore, werkzeug
from transformers import AutoModel, AutoTokenizer

if expect["backend"] == "mlx":
    import mlx.core as mx
    from mlx_vlm import generate, load, stream_generate
    from mlx_vlm.prompt_utils import apply_chat_template
    import mlx_vlm.models.deepseekocr_2
    report["metal"] = bool(mx.metal.is_available())
    report["mx_sum"] = float(mx.sum(mx.array([1.0, 2.0])).item())
else:
    import torch, torchvision, accelerate, addict, easydict, einops
    report["torch_cuda"] = torch.version.cuda
    report["cuda_available"] = bool(torch.cuda.is_available())
    if report["cuda_available"]:
        major, minor = torch.cuda.get_device_capability(0)
        report["device_name"] = torch.cuda.get_device_name(0)
        report["device_capability"] = "%d.%d" % (major, minor)
        report["arch_list"] = list(torch.cuda.get_arch_list())
        try:
            value = (torch.ones(8, device="cuda", dtype=torch.float16) * 2).sum().item()
            report["kernel_ok"] = value == 16.0
        except Exception as exc:
            report["kernel_ok"] = False
            report["kernel_error"] = str(exc)[:500]

print("${VERIFY_MARKER}" + json.dumps(report), flush=True)
`;

const PROBE_SCRIPT = 'import json, sys; print(json.dumps({"version": "%d.%d.%d" % sys.version_info[:3], "prefix": sys.prefix}))';

function setupError(code, message, { hint = null, output = null, cause = null } = {}) {
  const error = new Error(message);
  error.code = code;
  error.stage = 'setup';
  error.hint = hint;
  if (output) {
    error.stderrTail = tailText(output);
  }
  if (cause) {
    error.cause = cause;
  }
  return error;
}

function tailText(text, maxLines = 20) {
  return stripAnsi(text).split(/\r?\n/).filter((line) => line.trim()).slice(-maxLines).join('\n');
}

/** Wrap a failed setup command into a setup error with a cause-specific hint. */
function toSetupError(error, step) {
  if (error instanceof SetupCancelledError || error.code === 'setup_cancelled') {
    return setupError('setup_cancelled', 'Setup was cancelled. Choose Restart OCR engine to start it again.');
  }
  if (error.stage === 'setup') {
    return error;
  }
  if (error.code === 'setup_locked') {
    return setupError('setup_locked', error.message);
  }
  const output = error.output || '';
  const classified = classifySetupFailure(`${error.message}\n${output}`);
  const code = classified.code || (error.code === 'setup_timeout' ? 'setup_timeout' : 'setup_failed');
  const hint = classified.hint ||
    'The Python runtime could not be installed. Check the internet connection, then choose Restart OCR engine; ' +
    'Export Diagnostics includes the setup log.';
  const lastLine = tailText(output, 1);
  return setupError(code, `${step} failed: ${lastLine || error.message}`, { hint, output, cause: error });
}

function sha256File(filePath) {
  return crypto.createHash('sha256').update(fs.readFileSync(filePath)).digest('hex');
}

function readJson(filePath) {
  try {
    return JSON.parse(fs.readFileSync(filePath, 'utf-8'));
  } catch (error) {
    return null;
  }
}

function writeJsonAtomic(filePath, value) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const temporary = `${filePath}.${process.pid}.tmp`;
  fs.writeFileSync(temporary, `${JSON.stringify(value, null, 2)}\n`, 'utf-8');
  fs.renameSync(temporary, filePath);
}

function getVenvPython(venvDir, platform) {
  return platform === 'win32'
    ? path.join(venvDir, 'Scripts', 'python.exe')
    : path.join(venvDir, 'bin', 'python');
}

function freeBytesAt(targetPath) {
  let current = targetPath;
  for (;;) {
    try {
      const stats = fs.statfsSync(current);
      return Number(stats.bavail) * Number(stats.bsize);
    } catch (error) {
      const parent = path.dirname(current);
      if (parent === current) {
        return null;
      }
      current = parent;
    }
  }
}

function formatGb(bytes) {
  return `${(bytes / 1e9).toFixed(1)} GB`;
}

/**
 * Extra disk space an in-place `uv pip sync` to `pins` needs: the target's
 * download size when a large package (torch, the CUDA libraries, mlx) changes
 * or the installed versions cannot be read, else a small allowance. uv keeps
 * the unpacked wheels in its cache and links them into the venv, so the old
 * versions' files stay on disk until the cache is pruned after setup.
 */
function estimateSyncBytes({ target, pins, installed }) {
  if (!installed) {
    return target.download_bytes;
  }
  const changed = [...pins].filter(([name, version]) => installed.get(name) !== version).map(([name]) => name);
  if (changed.length === 0) {
    return 0;
  }
  return changed.some((name) => LARGE_PACKAGE_PATTERN.test(name))
    ? target.download_bytes
    : Math.min(SMALL_SYNC_BYTES, target.download_bytes);
}

/**
 * Resolve the runtime target from the hardware decision. A GPU that could not
 * be queried or identified keeps the previously installed target; on a first
 * install, an identified-but-unclassified GPU (compute capability unreadable)
 * gets the decision's fallback target.
 */
function resolveTarget({ hardware, manifest, platform, arch, marker, log }) {
  if (hardware.status === 'supported') {
    return { target: hardware.target, hardware, warnings: hardware.warnings || [] };
  }
  if (hardware.status === 'unsupported') {
    throw setupError(hardware.code || UNSUPPORTED_HARDWARE, hardware.message);
  }
  const previousId = previousTargetId(marker);
  const previous = previousId ? findTarget(manifest, { id: previousId, platform, arch }) : null;
  if (previous) {
    log('warn', `${hardware.message} Keeping the installed runtime target ${previous.id}.`);
    return {
      target: previous,
      // No device pin: which GPU this target was chosen for is not known now.
      hardware: { status: 'supported', target: previous, gpu: null, displayName: previous.display_name },
      warnings: [`${hardware.message} The installed ${previous.display_name} runtime is kept.`]
    };
  }
  const fallback = hardware.fallbackTarget
    ? findTarget(manifest, { id: hardware.fallbackTarget.id, platform, arch })
    : null;
  if (fallback) {
    const gpuName = hardware.gpu ? hardware.gpu.name : 'the NVIDIA GPU';
    log('warn', `${hardware.message} Installing the ${fallback.display_name} runtime, which serves every supported GPU except Blackwell.`);
    return {
      target: fallback,
      hardware: {
        status: 'supported',
        target: fallback,
        gpu: hardware.gpu || null,
        gpuCount: hardware.gpuCount,
        displayName: `${gpuName} (${fallback.display_name})`
      },
      warnings: [`${hardware.message} The ${fallback.display_name} runtime was installed; ` +
        'verification checks that it has kernels for this GPU.']
    };
  }
  throw setupError('gpu_detection_failed', hardware.message, {
    hint: 'Make sure the NVIDIA driver is installed and working (nvidia-smi should list the GPU), then choose Restart OCR engine. ' +
      describeSupportedSystems(manifest)
  });
}

/** Check verification output against the lock and the target. Returns { errors, warnings }. */
function evaluateVerification({ report, target, pins, manifest }) {
  const errors = [];
  const warnings = [];
  if (report.python !== manifest.python_version) {
    errors.push(`Python is ${report.python}, expected ${manifest.python_version}`);
  }
  for (const name of VERIFIED_PACKAGES[target.runtime_backend]) {
    const installed = report.packages[name];
    const pinned = pins.get(name);
    if (installed !== pinned) {
      errors.push(`${name} is ${installed || 'not installed'}, the lock pins ${pinned}`);
    }
  }
  const certifi = report.packages.certifi;
  if (certifi && manifest.certifi_min && compareDottedVersions(certifi, manifest.certifi_min) < 0) {
    errors.push(`certifi ${certifi} is older than ${manifest.certifi_min}`);
  }
  if (target.runtime_backend === 'mlx') {
    if (report.metal === false) {
      warnings.push('MLX reports that Metal is not available; OCR will be very slow.');
    }
    return { errors, warnings };
  }
  if (!String(report.torch_cuda || '').startsWith(target.cuda_version)) {
    errors.push(`torch is built for CUDA ${report.torch_cuda || 'none'}, expected ${target.cuda_version}`);
  }
  if (!report.cuda_available) {
    warnings.push('PyTorch cannot use the NVIDIA GPU right now (torch.cuda.is_available() is False). ' +
      'If OCR fails, update or reinstall the NVIDIA driver and restart the computer.');
  } else if (report.device_capability && !archListSupports(report.arch_list, report.device_capability)) {
    errors.push(`${report.device_name} (compute capability ${report.device_capability}) is not supported by this PyTorch build ` +
      `(${(report.arch_list || []).join(', ')})`);
  } else if (report.kernel_ok === false) {
    errors.push(`A test computation on ${report.device_name} failed: ${report.kernel_error || 'wrong result'}`);
  }
  return { errors, warnings };
}

/**
 * Run (or skip) first-run setup. Resolves
 *   { pythonExecutable, target, hardware, action, warnings, cudaVisibleDevices }
 * (cudaVisibleDevices: CUDA_VISIBLE_DEVICES for the backend, or null).
 *
 * ctx:
 *   paths     { requirementsDir, uvBinary, dataRoot, pythonEnvRoot, pythonInstallDir, venvDir,
 *               setupMarkerPath, uvCacheDir, pipCacheDir, modelCacheDir, legacyPythonEnvRoot }
 *   manifest  requirements/runtime.json
 *   hardware  detectHardwareTarget() result for this launch
 *   runner    createProcessRunner()
 *   onStatus(phase, message, progress), log(level, message)
 */
async function runManagedSetup(ctx) {
  const {
    paths,
    manifest,
    hardware,
    runner,
    platform = process.platform,
    arch = process.arch,
    appVersion = null,
    baseEnv = process.env,
    systemProxyUrl = null,
    onStatus = () => {},
    log = () => {},
    getFreeBytes = freeBytesAt,
    now = () => new Date()
  } = ctx;

  onStatus('setup-check', 'Checking the Python runtime...', 10);
  const marker = readJson(paths.setupMarkerPath);
  const resolved = resolveTarget({ hardware, manifest, platform, arch, marker, log });
  const { target } = resolved;
  const warnings = [...resolved.warnings];
  const displayName = resolved.hardware.displayName || target.display_name;
  onStatus('setup-detect-hardware', `Detected ${displayName}`, 12);

  if (platform === 'win32' && target.runtime_backend === 'torch') {
    const vcRuntime = checkWindowsVcRuntime({ systemRoot: baseEnv.SystemRoot || baseEnv.SYSTEMROOT, existsSync: fs.existsSync });
    if (!vcRuntime.ok) {
      throw setupError('vcredist_missing', describeMissingVcRuntime(vcRuntime.missing));
    }
  }

  const lockPath = getLockPath(paths.requirementsDir, target);
  if (!fs.existsSync(lockPath)) {
    throw setupError('runtime_invalid', `The dependency lock ${lockPath} is missing from this installation.`, {
      hint: 'Reinstall DeepSeek OCR.'
    });
  }
  if (!fs.existsSync(paths.uvBinary)) {
    throw setupError('runtime_invalid', `The bundled uv is missing (${paths.uvBinary}).`, {
      hint: 'Reinstall DeepSeek OCR. (Development checkouts: run scripts/download-uv.sh or scripts/download-uv.ps1.)'
    });
  }
  if (platform !== 'win32') {
    try {
      fs.chmodSync(paths.uvBinary, 0o755);
    } catch (error) {
      // Read-only install location: it is executable already or spawn reports it.
    }
  }

  const env = buildUvSetupEnv({
    baseEnv,
    uvCacheDir: paths.uvCacheDir,
    pipCacheDir: paths.pipCacheDir,
    pythonInstallDir: paths.pythonInstallDir,
    systemProxyUrl
  });
  // Verification imports transformers, which writes its cache version file
  // under HF_HOME; keep that in the data root and offline.
  const verifyEnv = {
    ...env,
    HF_HOME: paths.modelCacheDir,
    HF_HUB_CACHE: paths.modelCacheDir,
    HF_HUB_OFFLINE: '1',
    HF_HUB_DISABLE_TELEMETRY: '1'
  };
  // Several GPUs: verification and the backend must use the GPU the target
  // was chosen for (lib/gpu-target.js cudaDevicePin).
  const cudaVisibleDevices = target.runtime_backend === 'torch'
    ? cudaDevicePin({ hardware: resolved.hardware, env: baseEnv })
    : null;
  if (cudaVisibleDevices) {
    verifyEnv.CUDA_VISIBLE_DEVICES = cudaVisibleDevices;
    log('info', `Using ${resolved.hardware.gpu.name} (${cudaVisibleDevices}) as the CUDA device`);
  }
  // Children started while setup holds the lock are recorded in it, so a
  // later launch can stop them if this app crashes or is killed meanwhile.
  // Not on Windows, where the job object libuv puts them in ends them with
  // the app.
  let lock = null;
  const tracking = platform === 'win32' ? {} : {
    onSpawn: (info) => {
      if (lock) {
        lock.trackChild(info);
      }
    },
    onExit: (info) => {
      if (lock) {
        lock.untrackChild(info.pid);
      }
    }
  };
  const uv = (args, options = {}) => runner.run(paths.uvBinary, [...args, ...uvGlobalArgs()], {
    env,
    cwd: paths.pythonEnvRoot,
    label: 'uv',
    onLine: (line, stream) => log(stream === 'stderr' ? 'info' : 'debug', `[uv] ${line}`),
    ...tracking,
    ...options
  });

  fs.mkdirSync(paths.pythonEnvRoot, { recursive: true });
  let uvVersion;
  try {
    const result = await uv(['--version'], { timeoutMs: UV_VERSION_TIMEOUT_MS, onLine: null });
    uvVersion = (/^uv (\S+)/.exec(result.stdout.trim()) || [])[1] || null;
  } catch (error) {
    throw toSetupError(error, 'Starting the bundled uv');
  }
  if (uvVersion !== manifest.uv_version) {
    throw setupError('runtime_invalid', `The bundled uv is version ${uvVersion || 'unknown'}, but this release needs ${manifest.uv_version}.`, {
      hint: 'Reinstall DeepSeek OCR. (Development checkouts: run scripts/download-uv.sh or scripts/download-uv.ps1.)'
    });
  }

  const lockText = fs.readFileSync(lockPath, 'utf-8');
  const pins = parseLockPins(lockText);
  const spec = buildInstallSpec({
    target,
    lockFile: target.lock,
    lockHash: crypto.createHash('sha256').update(lockText).digest('hex'),
    pythonVersion: manifest.python_version,
    uvVersion
  });

  await reapOrphanedSetupChildren(paths.pythonEnvRoot, { platform, log }).catch((error) => {
    log('warn', `Could not check for setup processes left by an earlier run: ${error.message}`);
  });
  try {
    lock = acquireSetupLock(paths.pythonEnvRoot);
  } catch (error) {
    throw toSetupError(error, 'Setup');
  }
  const lockRefresh = setInterval(() => {
    try {
      lock.refresh();
    } catch (error) {
      // Best effort; a stale lock is only taken over after several minutes.
    }
  }, LOCK_REFRESH_MS);
  lockRefresh.unref();

  try {
    recoverInterruptedSwap(paths.venvDir, { log });
    const venvPython = getVenvPython(paths.venvDir, platform);
    const venv = await probeVenv({ runner, venvPython, env, cwd: paths.pythonEnvRoot, tracking });
    const decision = decideSetupAction({ marker, spec, venv });
    log('info', `Setup decision: ${decision.action} (${decision.reason}); target ${target.id}, lock ${target.lock}`);
    // A repair (marker needs_repair) is recorded for this lock, so the next
    // backend import failure is reported instead of rebuilding once more.
    const repairedLockHash = marker && marker.status === MARKER_STATUS_NEEDS_REPAIR
      ? spec.lock_hash
      : (marker && marker.repaired_lock_hash === spec.lock_hash ? spec.lock_hash : null);

    if (decision.action === 'reuse') {
      // The runtime verified when it was set up. A cleanup that failed then
      // (a file locked by antivirus) is retried here; cheap when nothing is left.
      cleanUpAfterSetup({ paths, manifest, platform, log });
      onStatus('setup-ready', `Using the installed ${displayName} runtime`, 35);
      return { pythonExecutable: venvPython, target, hardware: resolved.hardware, action: 'reuse', warnings, cudaVisibleDevices };
    }

    const pythonPresent = (() => {
      try {
        findStandalonePython(paths.pythonInstallDir, manifest.python_version, { platform });
        return true;
      } catch (error) {
        return false;
      }
    })();
    const fullInstall = decision.action === 'rebuild' || (marker && marker.gpu_target !== spec.gpu_target);
    const requiredBytes = DISK_HEADROOM_BYTES +
      (fullInstall
        ? target.install_bytes
        : estimateSyncBytes({ target, pins, installed: readInstalledVersions(paths.venvDir, { platform }) })) +
      (decision.action === 'rebuild' && !pythonPresent ? manifest.python_install_bytes : 0);
    const freeBytes = getFreeBytes(paths.pythonEnvRoot);
    if (freeBytes !== null && freeBytes < requiredBytes) {
      throw setupError('insufficient_disk_space',
        `Setting up the ${target.display_name} runtime needs about ${formatGb(requiredBytes)} of free space in ${paths.pythonEnvRoot}, ` +
        `but only ${formatGb(freeBytes)} is available.`,
        { hint: 'Free up disk space, then choose Restart OCR engine.' });
    }
    if (freeBytes !== null && freeBytes < requiredBytes + target.model_bytes) {
      warnings.push(`The OCR model needs about ${formatGb(target.model_bytes)} more after setup; ${formatGb(freeBytes)} is free.`);
    }
    fs.mkdirSync(paths.uvCacheDir, { recursive: true });

    const sync = async (venvDir, startProgress) => {
      const parser = createUvProgressParser(({ message, fraction }) => {
        onStatus('setup-install-deps', message, Math.round(startProgress + (85 - startProgress) * fraction));
      });
      const args = [
        'pip', 'sync', lockPath,
        '--python', getVenvPython(venvDir, platform),
        '--require-hashes',
        '--no-build',
        '--link-mode', getUvLinkMode(platform)
      ];
      if (target.torch_backend) {
        args.push('--torch-backend', target.torch_backend);
      }
      onStatus('setup-install-deps', `Installing the ${target.display_name} packages...`, startProgress);
      try {
        await uv(args, {
          onLine: (line, stream) => {
            log(stream === 'stderr' ? 'info' : 'debug', `[uv] ${line}`);
            parser.push(line);
          }
        });
      } catch (error) {
        throw toSetupError(error, 'Installing the Python packages');
      }
    };

    const verify = async (venvDir) => {
      onStatus('setup-verify', 'Verifying the Python runtime...', 88);
      const expect = JSON.stringify({ backend: target.runtime_backend, packages: VERIFIED_PACKAGES[target.runtime_backend] });
      let result;
      try {
        result = await runner.run(getVenvPython(venvDir, platform), ['-I', '-c', VERIFY_SCRIPT, expect], {
          env: verifyEnv,
          cwd: paths.pythonEnvRoot,
          timeoutMs: VERIFY_TIMEOUT_MS,
          label: 'Python runtime check',
          ...tracking,
          onLine: (line) => log('debug', `[verify] ${line}`)
        });
      } catch (error) {
        throw toSetupError(error, 'Verifying the Python runtime');
      }
      const line = result.stdout.split(/\r?\n/).reverse().find((candidate) => candidate.startsWith(VERIFY_MARKER));
      const report = line ? JSON.parse(line.slice(VERIFY_MARKER.length)) : null;
      if (!report) {
        throw setupError('setup_failed', 'The Python runtime check printed no result.', { output: result.output });
      }
      const verdict = evaluateVerification({ report, target, pins, manifest });
      if (verdict.errors.length > 0) {
        const gpuProblem = verdict.errors.some((message) => /not supported by this PyTorch build/.test(message));
        throw setupError(
          gpuProblem ? UNSUPPORTED_HARDWARE : 'runtime_verification_failed',
          `The installed Python runtime is not usable: ${verdict.errors.join('; ')}.`,
          { hint: gpuProblem ? describeSupportedSystems(manifest) : 'Choose Restart OCR engine to run setup again; if it keeps failing, export diagnostics and report an issue.' }
        );
      }
      warnings.push(...verdict.warnings);
      return report;
    };

    let verification;
    if (decision.action === 'rebuild') {
      onStatus('setup-init', `Setting up the ${target.display_name} runtime (${decision.reason})...`, 14);
      if (!pythonPresent) {
        onStatus('setup-install-python', `Installing Python ${manifest.python_version}...`, 15);
        try {
          await uv(['python', 'install', manifest.python_version, '--install-dir', paths.pythonInstallDir, '--no-bin', '--no-registry'], {
            timeoutMs: PYTHON_INSTALL_TIMEOUT_MS
          });
        } catch (error) {
          throw toSetupError(error, `Installing Python ${manifest.python_version}`);
        }
      }
      const standalonePython = findStandalonePython(paths.pythonInstallDir, manifest.python_version, { platform });
      verification = await buildVenvWithSwap({
        venvDir: paths.venvDir,
        log,
        platform,
        build: async (stagingDir) => {
          onStatus('setup-create-venv', 'Creating the virtual environment...', 20);
          try {
            await uv(['venv', stagingDir, '--python', standalonePython, '--relocatable', '--no-project'], {
              timeoutMs: VENV_CREATE_TIMEOUT_MS
            });
          } catch (error) {
            throw toSetupError(error, 'Creating the virtual environment');
          }
          await sync(stagingDir, 22);
        },
        verify
      });
    } else {
      onStatus('setup-update', `Updating the ${target.display_name} runtime (${decision.reason})...`, 15);
      // Recorded before anything changes, so an interrupted update syncs again.
      writeJsonAtomic(paths.setupMarkerPath, buildSetupMarker({
        spec, status: MARKER_STATUS_SYNCING, hardware: resolved.hardware, appVersion, repairedLockHash, updatedAt: now().toISOString()
      }));
      await sync(paths.venvDir, 22);
      try {
        verification = await verify(paths.venvDir);
      } catch (error) {
        if (!REBUILD_WOULD_NOT_HELP.has(error.code)) {
          // The in-place update left a runtime that does not work: the next
          // attempt rebuilds it in venv.new instead of syncing it again.
          writeJsonAtomic(paths.setupMarkerPath, buildSetupMarker({
            spec, status: MARKER_STATUS_NEEDS_REPAIR, hardware: resolved.hardware, appVersion, updatedAt: now().toISOString()
          }));
          error.hint = 'Choose Restart OCR engine to rebuild the Python runtime; if that fails too, export diagnostics and report an issue.';
        }
        throw error;
      }
    }

    writeJsonAtomic(paths.setupMarkerPath, buildSetupMarker({
      spec,
      status: MARKER_STATUS_COMPLETE,
      hardware: resolved.hardware,
      verification: { ...verification, warnings },
      appVersion,
      pythonExecutable: venvPython,
      repairedLockHash,
      updatedAt: now().toISOString()
    }));
    for (const warning of warnings) {
      log('warn', warning);
    }

    cleanUpAfterSetup({ paths, manifest, platform, log });
    await uv(['cache', 'prune'], { timeoutMs: CACHE_PRUNE_TIMEOUT_MS }).catch((error) => {
      log('warn', `uv cache prune failed: ${error.message}`);
    });
    onStatus('setup-complete', 'Python runtime ready', 95);
    return { pythonExecutable: venvPython, target, hardware: resolved.hardware, action: decision.action, warnings, cudaVisibleDevices };
  } catch (error) {
    throw toSetupError(error, 'Setup');
  } finally {
    clearInterval(lockRefresh);
    lock.release();
  }
}

async function probeVenv({ runner, venvPython, env, cwd, tracking = {} }) {
  if (!fs.existsSync(venvPython)) {
    return { exists: false, ok: false };
  }
  try {
    const result = await runner.run(venvPython, ['-I', '-c', PROBE_SCRIPT], {
      env, cwd, timeoutMs: PROBE_TIMEOUT_MS, label: 'Python probe', ...tracking
    });
    const info = JSON.parse(result.stdout.trim().split(/\r?\n/).pop());
    return { exists: true, ok: true, pythonVersion: info.version };
  } catch (error) {
    if (error instanceof SetupCancelledError) {
      throw error;
    }
    return { exists: true, ok: false };
  }
}

function cleanUpAfterSetup({ paths, manifest, platform, log }) {
  try {
    const removed = removeStalePythonInstalls({
      pythonInstallDir: paths.pythonInstallDir, keepVersion: manifest.python_version, venvDir: paths.venvDir, platform, log
    });
    if (removed.length > 0) {
      log('info', `Removed old Python installs: ${removed.join(', ')}`);
    }
  } catch (error) {
    log('warn', `Could not remove old Python installs: ${error.message}`);
  }
  if (paths.legacyPythonEnvRoot) {
    try {
      const result = removeLegacyPythonEnv({
        legacyRoot: paths.legacyPythonEnvRoot, pythonEnvRoot: paths.pythonEnvRoot, dataRoot: paths.dataRoot, platform
      });
      if (result.action === 'removed') {
        log('info', `Removed the pre-2.1 Python runtime ${paths.legacyPythonEnvRoot}`);
      } else if (result.action === 'kept') {
        log('warn', `Kept the pre-2.1 Python runtime ${paths.legacyPythonEnvRoot}: ${result.reason}`);
      }
    } catch (error) {
      log('warn', `Could not remove the pre-2.1 Python runtime ${paths.legacyPythonEnvRoot}: ${error.message}`);
    }
  }
}

/**
 * The top-level module an import failure names, from the last line of `text`
 * that says which one ("No module named 'x.y'", "cannot import name 'n' from
 * 'x.y'", "DLL load failed while importing _C"), or null.
 */
function failedImportModule(text) {
  const patterns = [
    /No module named '([^']+)'/,
    /cannot import name '[^']*' from (?:partially initialized module )?'([^']+)'/,
    /DLL load failed while importing ([\w.]+)/
  ];
  const lines = String(text || '').split(/\r?\n/).reverse();
  for (const line of lines) {
    for (const pattern of patterns) {
      const match = pattern.exec(line);
      if (match) {
        return match[1].split('.', 1)[0];
      }
    }
  }
  return null;
}

/**
 * Module names that belong to the app itself, not to the runtime: the
 * `backend` package and every module or package in the backend directory
 * (the backend runs as a script, so siblings import by bare name).
 */
function listAppModules(backendDir) {
  const names = new Set(['backend']);
  try {
    for (const entry of fs.readdirSync(backendDir, { withFileTypes: true })) {
      if (entry.isFile() && entry.name.endsWith('.py')) {
        names.add(entry.name.slice(0, -3));
      } else if (entry.isDirectory() && !entry.name.startsWith('__')) {
        names.add(entry.name);
      }
    }
  } catch (error) {
    // Without the directory listing only `backend` is known.
  }
  return names;
}

/**
 * After the backend failed to import its packages from a runtime that setup
 * had completed (files removed by antivirus or by hand), make the next setup
 * rebuild it. Never for a failure in the app's own modules (a rebuild cannot
 * fix those), and at most once per lock: a runtime that a repair rebuilt and
 * verified, and that still does not import, would only be rebuilt again and
 * again on every Retry.
 * Returns { marked, reason } with reason 'marked', 'no_marker' (setup did not
 * complete a runtime), 'app_code' or 'already_repaired'.
 */
function markRuntimeForRepair(setupMarkerPath, { importText = '', appModules = new Set(), now = () => new Date() } = {}) {
  const marker = readJson(setupMarkerPath);
  if (!marker || marker.schema !== SETUP_MARKER_SCHEMA || marker.status !== MARKER_STATUS_COMPLETE) {
    return { marked: false, reason: 'no_marker' };
  }
  const moduleName = failedImportModule(importText);
  if (moduleName && appModules.has(moduleName)) {
    return { marked: false, reason: 'app_code', module: moduleName };
  }
  if (marker.repaired_lock_hash && marker.repaired_lock_hash === marker.lock_hash) {
    return { marked: false, reason: 'already_repaired', module: moduleName };
  }
  writeJsonAtomic(setupMarkerPath, {
    ...marker,
    status: MARKER_STATUS_NEEDS_REPAIR,
    repair_requested_at: now().toISOString(),
    repair_reason: moduleName ? `backend could not import ${moduleName}` : 'backend import failure'
  });
  return { marked: true, reason: 'marked', module: moduleName };
}

/**
 * Size and time estimates for the preflight report, from the manifest.
 *   target    runtime target or null (unknown/unsupported)
 *   setupDone the marker says the runtime is complete for this target
 */
function estimateSetupNeeds({ manifest, target, setupDone, modelPresent }) {
  if (!target) {
    return null;
  }
  const downloadBytes = (setupDone ? 0 : target.download_bytes + manifest.python_install_bytes / 4) +
    (modelPresent ? 0 : target.model_bytes);
  const requiredBytes = (setupDone ? 0 : target.install_bytes + manifest.python_install_bytes) +
    (modelPresent ? 0 : target.model_bytes) + DISK_HEADROOM_BYTES;
  return { downloadBytes: Math.round(downloadBytes), requiredBytes: Math.round(requiredBytes) };
}

module.exports = {
  VERIFY_SCRIPT,
  estimateSetupNeeds,
  estimateSyncBytes,
  evaluateVerification,
  failedImportModule,
  getVenvPython,
  listAppModules,
  markRuntimeForRepair,
  readJson,
  resolveTarget,
  runManagedSetup,
  sha256File,
  toSetupError
};
