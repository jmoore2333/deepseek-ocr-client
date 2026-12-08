#!/usr/bin/env node
'use strict';

// Compile the hash locks in requirements/locks/ from the .in files, with the
// pinned uv in runtime/ (scripts/download-uv.sh or .ps1 stages it).
//
//   node scripts/compile-python-locks.js            rewrite every lock
//   node scripts/compile-python-locks.js --check    fail if a committed lock is stale
//   node scripts/compile-python-locks.js --only mlx,base-universal
//
// Each runtime target in requirements/runtime.json gets one lock per platform:
// `uv pip compile --generate-hashes --no-build` for Python 3.11 and the target's
// platform, with packages published after "exclude_newer" ignored so a rerun
// gives the same result. CUDA locks take torch/torchvision from the PyTorch
// index (--torch-backend). The result is checked against the invariants in
// lib/runtime-manifest.js (certifi floor, mlx-vlm 0.5.0, transformers 4.46.3,
// hashes on every pin, no torch in the MLX lock).

const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawnSync } = require('child_process');
const { loadRuntimeManifest, validateLockText } = require('../lib/runtime-manifest');

const PROJECT_ROOT = path.resolve(__dirname, '..');
const REQUIREMENTS_DIR = path.join(PROJECT_ROOT, 'requirements');
const UV_BINARY = path.join(PROJECT_ROOT, 'runtime', process.platform === 'win32' ? 'uv.exe' : 'uv');
const CUSTOM_COMPILE_COMMAND = 'node scripts/compile-python-locks.js';

function parseArgs(argv) {
  const options = { check: false, only: null };
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === '--check') {
      options.check = true;
    } else if (arg === '--only') {
      options.only = new Set(String(argv[index + 1] || '').split(',').filter(Boolean));
      index += 1;
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }
  return options;
}

function lockJobs(manifest) {
  const jobs = manifest.targets.map((target) => ({
    name: path.basename(target.lock, '.txt'),
    id: target.id,
    target,
    lock: target.lock,
    inputs: [target.input],
    args: [
      '--python-platform', target.python_platform,
      ...(target.overrides ? ['--override', target.overrides] : []),
      ...(target.torch_backend ? ['--torch-backend', target.torch_backend] : [])
    ],
    env: target.macosx_deployment_target ? { MACOSX_DEPLOYMENT_TARGET: target.macosx_deployment_target } : {}
  }));
  for (const extra of manifest.extra_locks || []) {
    jobs.push({
      name: path.basename(extra.lock, '.txt'),
      id: extra.id,
      target: null,
      lock: extra.lock,
      inputs: extra.inputs,
      args: ['--universal'],
      env: {}
    });
  }
  return jobs;
}

function hermeticEnv(cacheDir, extra) {
  const env = {};
  for (const [key, value] of Object.entries(process.env)) {
    if (!key.toUpperCase().startsWith('UV_') && key.toUpperCase() !== 'MACOSX_DEPLOYMENT_TARGET') {
      env[key] = value;
    }
  }
  return { ...env, UV_NO_CONFIG: '1', UV_CACHE_DIR: cacheDir, UV_NO_PROGRESS: '1', ...extra };
}

// The uv cache supplies the hashes written into the locks, so another local
// user must not be able to write to it: a fixed name under the shared temp
// folder (/tmp) could be created and filled first. Problem text, or null.
function privateDirProblem(dir, { platform = process.platform, uid = process.getuid ? process.getuid() : null } = {}) {
  let stats;
  try {
    stats = fs.lstatSync(dir);
  } catch (error) {
    return `cannot be read (${error.code || error.message})`;
  }
  if (stats.isSymbolicLink() || !stats.isDirectory()) {
    return 'is not a real folder (a link or a file)';
  }
  if (platform === 'win32' || uid === null) {
    return null; // Windows temp and profile folders are per user.
  }
  if (stats.uid !== uid) {
    return 'belongs to another user';
  }
  if ((stats.mode & 0o022) !== 0) {
    return 'is writable by other users (chmod 700 it)';
  }
  return null;
}

// Default: a private cache inside this run's mkdtemp folder (removed at the end).
// DEEPSEEK_OCR_LOCK_CACHE_DIR keeps a cache between runs, if it is private.
function prepareCacheDir(scratchDir, env = process.env, checkOptions = {}) {
  const requested = env.DEEPSEEK_OCR_LOCK_CACHE_DIR;
  if (!requested) {
    const dir = path.join(scratchDir, 'uv-cache');
    fs.mkdirSync(dir, { mode: 0o700 });
    return dir;
  }
  const dir = path.resolve(requested);
  fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
  const problem = privateDirProblem(dir, checkOptions);
  if (problem) {
    throw new Error(`DEEPSEEK_OCR_LOCK_CACHE_DIR ${dir} ${problem}; use a private folder or unset it.`);
  }
  return dir;
}

function checkUvVersion(manifest) {
  if (!fs.existsSync(UV_BINARY)) {
    throw new Error(`${UV_BINARY} is missing. Run scripts/download-uv.sh (or .ps1) first.`);
  }
  const result = spawnSync(UV_BINARY, ['--version'], { encoding: 'utf8' });
  const reported = (result.stdout || '').trim();
  if (result.status !== 0 || !reported.startsWith(`uv ${manifest.uv_version}`)) {
    throw new Error(`Expected uv ${manifest.uv_version} in runtime/, found: ${reported || result.stderr}`);
  }
}

function compile(job, manifest, outputPath, cacheDir) {
  const args = [
    'pip', 'compile', ...job.inputs,
    '--no-config',
    '--generate-hashes',
    '--no-build',
    '--python-version', manifest.python_version,
    '--exclude-newer', manifest.exclude_newer,
    '--custom-compile-command', CUSTOM_COMPILE_COMMAND,
    '--output-file', outputPath,
    '--quiet',
    ...job.args
  ];
  const result = spawnSync(UV_BINARY, args, {
    cwd: REQUIREMENTS_DIR,
    env: hermeticEnv(cacheDir, job.env),
    encoding: 'utf8'
  });
  if (result.status !== 0) {
    throw new Error(`uv pip compile failed for ${job.name}:\n${result.stderr || result.stdout}`);
  }
}

function main() {
  const options = parseArgs(process.argv.slice(2));
  const manifest = loadRuntimeManifest(REQUIREMENTS_DIR);
  checkUvVersion(manifest);
  const jobs = lockJobs(manifest).filter((job) => !options.only || options.only.has(job.name) || options.only.has(job.id));
  if (jobs.length === 0) {
    throw new Error('No lock matches --only');
  }
  const scratchDir = fs.mkdtempSync(path.join(os.tmpdir(), 'deepseek-ocr-locks-'));
  let failures = 0;
  try {
    const cacheDir = prepareCacheDir(scratchDir);
    for (const job of jobs) {
      const lockPath = path.join(REQUIREMENTS_DIR, ...job.lock.split('/'));
      const outputPath = options.check ? path.join(scratchDir, `${job.name}.txt`) : lockPath;
      fs.mkdirSync(path.dirname(outputPath), { recursive: true });
      // Recompile from scratch: an existing output file would make uv prefer its pins.
      if (!options.check) {
        fs.rmSync(outputPath, { force: true });
      }
      process.stdout.write(`${options.check ? 'Checking' : 'Compiling'} ${job.lock}... `);
      compile(job, manifest, outputPath, cacheDir);
      const text = fs.readFileSync(outputPath, 'utf8');
      const problems = validateLockText({ manifest, target: job.target, text });
      if (options.check) {
        const committed = fs.existsSync(lockPath) ? fs.readFileSync(lockPath, 'utf8') : null;
        if (committed !== text) {
          problems.push(`${job.lock} is out of date; run ${CUSTOM_COMPILE_COMMAND}`);
        }
      }
      if (problems.length > 0) {
        failures += 1;
        console.log('FAILED');
        for (const problem of problems) {
          console.log(`  - ${problem}`);
        }
      } else {
        const pins = text.split(/\r?\n/).filter((line) => /^[A-Za-z0-9]/.test(line)).length;
        console.log(`ok (${pins} packages)`);
      }
    }
  } finally {
    fs.rmSync(scratchDir, { recursive: true, force: true });
  }
  if (failures > 0) {
    process.exitCode = 1;
  }
}

if (require.main === module) {
  try {
    main();
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}

module.exports = { prepareCacheDir, privateDirProblem };
