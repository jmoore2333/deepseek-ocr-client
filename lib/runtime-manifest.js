'use strict';

// The managed Python runtime is described by requirements/runtime.json: the
// pinned CPython and uv versions and, per runtime target (MLX, CUDA 12.4,
// CUDA 12.8) and platform, the hash lock to install plus the GPU and driver
// range it serves. main.js, start.py and scripts/compile-python-locks.js all
// read it, so the pins and thresholds live in one place.

const fs = require('fs');
const path = require('path');

const MANIFEST_FILE = 'runtime.json';
const MANIFEST_SCHEMA = 1;
const VERSION_PATTERN = /^\d+\.\d+\.\d+$/;

function fail(message) {
  throw new Error(`Invalid runtime manifest: ${message}`);
}

function validateTarget(target, index) {
  const where = `targets[${index}]`;
  for (const key of ['id', 'display_name', 'runtime_backend', 'platform', 'arch', 'input', 'lock', 'python_platform']) {
    if (typeof target[key] !== 'string' || !target[key]) {
      fail(`${where}.${key} must be a non-empty string`);
    }
  }
  if (!['mlx', 'torch'].includes(target.runtime_backend)) {
    fail(`${where}.runtime_backend must be 'mlx' or 'torch'`);
  }
  if (target.runtime_backend === 'torch') {
    for (const key of ['torch_backend', 'cuda_version', 'min_compute_capability', 'max_compute_capability', 'min_driver_version']) {
      if (typeof target[key] !== 'string' || !target[key]) {
        fail(`${where}.${key} is required for torch targets`);
      }
    }
  }
  for (const key of ['download_bytes', 'install_bytes', 'model_bytes']) {
    if (!Number.isFinite(target[key]) || target[key] <= 0) {
      fail(`${where}.${key} must be a positive number`);
    }
  }
  if (target.lock.includes('..') || path.isAbsolute(target.lock)) {
    fail(`${where}.lock must be a relative path inside requirements/`);
  }
}

function validateManifest(manifest) {
  if (!manifest || typeof manifest !== 'object') {
    fail('not an object');
  }
  if (manifest.schema !== MANIFEST_SCHEMA) {
    fail(`unsupported schema ${manifest.schema}`);
  }
  for (const key of ['python_version', 'uv_version']) {
    if (typeof manifest[key] !== 'string' || !VERSION_PATTERN.test(manifest[key])) {
      fail(`${key} must be an exact X.Y.Z version`);
    }
  }
  if (!Array.isArray(manifest.targets) || manifest.targets.length === 0) {
    fail('targets must be a non-empty array');
  }
  manifest.targets.forEach(validateTarget);
  const seen = new Set();
  for (const target of manifest.targets) {
    const key = `${target.id}/${target.platform}/${target.arch}`;
    if (seen.has(key)) {
      fail(`duplicate target ${key}`);
    }
    seen.add(key);
  }
  return manifest;
}

function loadRuntimeManifest(requirementsDir) {
  const manifestPath = path.join(requirementsDir, MANIFEST_FILE);
  let manifest;
  try {
    manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf-8'));
  } catch (error) {
    throw new Error(`Cannot read the runtime manifest ${manifestPath}: ${error.message}`);
  }
  return validateManifest(manifest);
}

/** Targets available on this OS and CPU architecture. */
function listTargets(manifest, { platform, arch }) {
  return manifest.targets.filter((target) => target.platform === platform && target.arch === arch);
}

function findTarget(manifest, { id, platform, arch }) {
  return listTargets(manifest, { platform, arch }).find((target) => target.id === id) || null;
}

function getLockPath(requirementsDir, target) {
  return path.join(requirementsDir, ...target.lock.split('/'));
}

/** PEP 503 normalized project name. */
function normalizePackageName(name) {
  return String(name).trim().toLowerCase().replace(/[-_.]+/g, '-');
}

/** `name==version` pins of a compiled lock, keyed by normalized name. */
function parseLockPins(text) {
  const pins = new Map();
  for (const line of String(text).split(/\r?\n/)) {
    const match = /^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?==([^\s;\\]+)/.exec(line);
    if (match) {
      pins.set(normalizePackageName(match[1]), match[2]);
    }
  }
  return pins;
}

/**
 * Compare dotted numeric versions ("525.60.13", "2026.10.19", "8.6").
 * Missing components count as 0; a local suffix ("+cu124") is ignored.
 */
function compareDottedVersions(left, right) {
  const parse = (value) => String(value).split('+', 1)[0].split('.').map((part) => Number.parseInt(part, 10) || 0);
  const a = parse(left);
  const b = parse(right);
  for (let index = 0; index < Math.max(a.length, b.length); index += 1) {
    const difference = (a[index] || 0) - (b[index] || 0);
    if (difference !== 0) {
      return difference < 0 ? -1 : 1;
    }
  }
  return 0;
}

/**
 * Invariants every committed lock must keep. Returns a list of problems
 * (empty when the lock is fine).
 */
function validateLockText({ manifest, target, text }) {
  const problems = [];
  const pins = parseLockPins(text);
  if (pins.size === 0) {
    return ['the lock pins no packages'];
  }
  const lines = String(text).split(/\r?\n/);
  for (let index = 0; index < lines.length; index += 1) {
    if (/^[A-Za-z0-9]/.test(lines[index]) && !/--hash=sha256:/.test(lines[index + 1] || '')) {
      problems.push(`${lines[index].split(' ', 1)[0]} has no --hash`);
    }
  }
  const certifi = pins.get('certifi');
  if (!certifi) {
    problems.push('certifi is not pinned');
  } else if (manifest.certifi_min && compareDottedVersions(certifi, manifest.certifi_min) < 0) {
    problems.push(`certifi ${certifi} is older than ${manifest.certifi_min}`);
  }
  if (pins.get('transformers') !== '4.46.3') {
    problems.push(`transformers must be 4.46.3, found ${pins.get('transformers') || 'none'}`);
  }
  if (target && target.runtime_backend === 'mlx') {
    if (pins.get('mlx-vlm') !== '0.5.0') {
      problems.push(`mlx-vlm must be 0.5.0, found ${pins.get('mlx-vlm') || 'none'}`);
    }
    for (const name of ['torch', 'torchvision', 'accelerate']) {
      if (pins.has(name)) {
        problems.push(`${name} must not be part of the MLX lock`);
      }
    }
  }
  if (target && target.runtime_backend === 'torch') {
    for (const name of ['torch', 'torchvision']) {
      const version = pins.get(name);
      if (!version || !version.endsWith(`+${target.torch_backend}`)) {
        problems.push(`${name} must be a +${target.torch_backend} build, found ${version || 'none'}`);
      }
    }
    if (pins.has('torchaudio')) {
      problems.push('torchaudio is not needed');
    }
  }
  return problems;
}

module.exports = {
  MANIFEST_FILE,
  MANIFEST_SCHEMA,
  compareDottedVersions,
  findTarget,
  getLockPath,
  listTargets,
  loadRuntimeManifest,
  normalizePackageName,
  parseLockPins,
  validateLockText,
  validateManifest
};
