'use strict';

// Which machines the app supports (owner decision D7) and the early refusal of
// the others, before first-run setup downloads anything:
//   - Apple Silicon Macs on macOS 14 (Darwin 23) or later: MLX runtime;
//   - Windows or Linux on x64 with an NVIDIA GPU: CUDA (torch) runtime, see
//     lib/gpu-target.js for the GPU and driver requirements.
// Intel Macs (and x64 builds under Rosetta), macOS 13 and older, ARM PCs and
// CPU-only Windows/Linux machines cannot run DeepSeek-OCR-2 and are refused.

const path = require('path');
const { compareDottedVersions, listTargets } = require('./runtime-manifest');

const UNSUPPORTED_HARDWARE = 'unsupported_hardware';
// Darwin 23 is macOS 14 Sonoma; mlx 0.31 and mlx-vlm 0.5 need it.
const MIN_DARWIN_MAJOR = 23;
const MIN_MACOS_LABEL = 'macOS 14 (Sonoma)';
// torch's c10.dll imports MSVCP140.dll from the Microsoft Visual C++
// 2015-2022 Redistributable. Neither the torch wheel nor the standalone Python
// ships it (Python brings only vcruntime140*.dll, next to python.exe), so it
// must come from System32; the redistributable installs all its DLLs together.
const VC_RUNTIME_DLLS = ['msvcp140.dll'];
const VC_REDIST_URL = 'https://aka.ms/vs/17/release/vc_redist.x64.exe';

function darwinMajor(osRelease) {
  const major = Number.parseInt(String(osRelease || '').split('.', 1)[0], 10);
  return Number.isFinite(major) ? major : null;
}

/** Marketing major version of macOS for a Darwin kernel release ("23.4.0" -> "14"). */
function macosVersionForDarwin(osRelease) {
  const major = darwinMajor(osRelease);
  if (major === null) {
    return null;
  }
  if (major >= 25) {
    return String(major + 1); // Darwin 25 is macOS 26 (Tahoe)
  }
  if (major >= 20) {
    return String(major - 9); // Darwin 20..24 are macOS 11..15
  }
  return `10.${major - 4}`;
}

function minVersion(values) {
  return values.reduce((lowest, value) => (lowest === null || compareDottedVersions(value, lowest) < 0 ? value : lowest), null);
}

/** One sentence that names every supported configuration, built from the manifest. */
function describeSupportedSystems(manifest) {
  const cudaTargets = manifest.targets.filter((target) => target.runtime_backend === 'torch');
  const minCc = minVersion(cudaTargets.map((target) => target.min_compute_capability)) || '5.0';
  const baseDriver = (platform) => {
    const targets = cudaTargets.filter((target) => target.platform === platform);
    const lowestCc = minVersion(targets.map((target) => target.min_compute_capability));
    const target = targets.find((candidate) => candidate.min_compute_capability === lowestCc);
    return target ? target.min_driver_version : null;
  };
  const blackwell = cudaTargets.filter((target) => compareDottedVersions(target.min_compute_capability, '10.0') >= 0);
  const blackwellDriver = minVersion(blackwell.map((target) => target.min_driver_version));
  const drivers = [
    baseDriver('win32') ? `${baseDriver('win32')} or newer on Windows` : null,
    baseDriver('linux') ? `${baseDriver('linux')} or newer on Linux` : null
  ].filter(Boolean).join(' and ');
  const blackwellNote = blackwellDriver
    ? ` (RTX 50 series and other Blackwell GPUs need driver ${blackwellDriver.split('.', 1)[0]} or newer)`
    : '';
  return 'DeepSeek OCR supports Apple Silicon Macs (M1 or newer) running ' +
    `${MIN_MACOS_LABEL} or later, and Windows or Linux x64 PCs with an NVIDIA GPU of compute capability ` +
    `${minCc} or higher (GeForce GTX 900 series or newer) with NVIDIA driver ${drivers}${blackwellNote}. ` +
    'Intel Macs and computers without a supported NVIDIA GPU cannot run the OCR model.';
}

function unsupported(reason, summary, manifest) {
  return {
    supported: false,
    code: UNSUPPORTED_HARDWARE,
    reason,
    message: `${summary} ${describeSupportedSystems(manifest)}`
  };
}

/**
 * First half of the D7 decision: OS, CPU architecture and macOS version.
 * Returns { supported: true, runtimeBackend: 'mlx'|'torch' } (torch still needs
 * an NVIDIA GPU, checked by lib/gpu-target.js) or an unsupported_hardware result.
 */
function evaluatePlatformSupport({ platform, arch, osRelease, runningUnderTranslation = false, manifest }) {
  if (platform === 'darwin') {
    if (runningUnderTranslation) {
      return unsupported(
        'rosetta',
        'This copy of DeepSeek OCR is the Intel (x64) build running under Rosetta. Install the Apple Silicon (arm64) build instead.',
        manifest
      );
    }
    if (arch !== 'arm64') {
      return unsupported('intel_mac', 'This Mac has an Intel processor.', manifest);
    }
    const major = darwinMajor(osRelease);
    if (major === null || major < MIN_DARWIN_MAJOR) {
      const version = macosVersionForDarwin(osRelease);
      return unsupported(
        'macos_too_old',
        `This Mac runs macOS ${version || 'an unknown version'}, but the Apple Silicon runtime (MLX) needs ${MIN_MACOS_LABEL} or later.`,
        manifest
      );
    }
  } else if (platform === 'win32' || platform === 'linux') {
    if (runningUnderTranslation || arch !== 'x64') {
      const os = platform === 'win32' ? 'Windows' : 'Linux';
      return unsupported(
        'unsupported_arch',
        `${os} on ${runningUnderTranslation ? 'ARM (x64 emulation)' : arch} is not supported: the NVIDIA CUDA runtime is only available for x64 PCs.`,
        manifest
      );
    }
  } else {
    return unsupported('unsupported_platform', `The ${platform} operating system is not supported.`, manifest);
  }

  const targets = listTargets(manifest, { platform, arch });
  if (targets.length === 0) {
    return unsupported('unsupported_platform', `No runtime is available for ${platform}/${arch}.`, manifest);
  }
  return { supported: true, runtimeBackend: targets[0].runtime_backend };
}

/**
 * Windows only: is the Visual C++ 2015-2022 x64 runtime installed? torch's
 * DLLs need it, and without it `import torch` fails after a multi-GB download.
 */
function checkWindowsVcRuntime({ systemRoot, existsSync }) {
  const system32 = path.win32.join(systemRoot || 'C:\\Windows', 'System32');
  const missing = VC_RUNTIME_DLLS.filter((name) => !existsSync(path.win32.join(system32, name)));
  return { ok: missing.length === 0, missing };
}

function describeMissingVcRuntime(missing) {
  return 'The Microsoft Visual C++ 2015-2022 Redistributable (x64) is not installed' +
    `${missing && missing.length ? ` (missing ${missing.join(', ')})` : ''}. ` +
    `PyTorch needs it. Install it from ${VC_REDIST_URL}, then restart DeepSeek OCR.`;
}

module.exports = {
  MIN_DARWIN_MAJOR,
  UNSUPPORTED_HARDWARE,
  VC_REDIST_URL,
  VC_RUNTIME_DLLS,
  checkWindowsVcRuntime,
  describeMissingVcRuntime,
  describeSupportedSystems,
  evaluatePlatformSupport,
  macosVersionForDarwin
};
