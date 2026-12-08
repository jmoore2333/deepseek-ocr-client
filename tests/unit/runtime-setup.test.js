'use strict';

const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');

const { findTarget, getLockPath, loadRuntimeManifest, parseLockPins } = require('../../lib/runtime-manifest');
const {
  estimateSetupNeeds,
  estimateSyncBytes,
  evaluateVerification,
  failedImportModule,
  listAppModules,
  markRuntimeForRepair,
  resolveTarget,
  runManagedSetup,
  toSetupError
} = require('../../lib/runtime-setup');
const { SetupCancelledError } = require('../../lib/setup-process');

const ROOT = path.resolve(__dirname, '..', '..');
const REQUIREMENTS_DIR = path.join(ROOT, 'requirements');
const manifest = loadRuntimeManifest(REQUIREMENTS_DIR);
const MLX = findTarget(manifest, { id: 'mlx', platform: 'darwin', arch: 'arm64' });
const CU124_LINUX = findTarget(manifest, { id: 'cuda-cu124', platform: 'linux', arch: 'x64' });
const CU124_WINDOWS = findTarget(manifest, { id: 'cuda-cu124', platform: 'win32', arch: 'x64' });
const CU128_LINUX = findTarget(manifest, { id: 'cuda-cu128', platform: 'linux', arch: 'x64' });

function makePaths(t) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'runtime-setup-test-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const dataRoot = path.join(root, 'data');
  const pythonEnvRoot = path.join(dataRoot, 'python_env');
  fs.mkdirSync(dataRoot, { recursive: true });
  const uvBinary = path.join(root, 'app', 'runtime', 'uv');
  fs.mkdirSync(path.dirname(uvBinary), { recursive: true });
  fs.writeFileSync(uvBinary, '');
  return {
    root,
    requirementsDir: REQUIREMENTS_DIR,
    uvBinary,
    dataRoot,
    pythonEnvRoot,
    pythonInstallDir: path.join(pythonEnvRoot, 'python'),
    venvDir: path.join(pythonEnvRoot, 'venv'),
    setupMarkerPath: path.join(pythonEnvRoot, '.setup-complete.json'),
    uvCacheDir: path.join(pythonEnvRoot, 'uv-cache'),
    pipCacheDir: path.join(pythonEnvRoot, 'pip-cache'),
    modelCacheDir: path.join(dataRoot, 'models'),
    legacyPythonEnvRoot: path.join(root, 'userData', 'python_env')
  };
}

function lockPins(target) {
  return parseLockPins(fs.readFileSync(getLockPath(REQUIREMENTS_DIR, target), 'utf-8'));
}

function lockHash(target) {
  return crypto.createHash('sha256').update(fs.readFileSync(getLockPath(REQUIREMENTS_DIR, target))).digest('hex');
}

function writeFakeVenv(venvDir, pythonVersion) {
  fs.mkdirSync(path.join(venvDir, 'bin'), { recursive: true });
  fs.writeFileSync(path.join(venvDir, 'bin', 'python'), pythonVersion);
  fs.writeFileSync(path.join(venvDir, 'pyvenv.cfg'), `home = /x\nversion_info = ${pythonVersion}\n`);
}

/**
 * A scripted stand-in for createProcessRunner(): plays uv and Python against
 * the temp directory. options.verify(report) may adjust the verification report.
 */
function fakeRunner(paths, target, options = {}) {
  const calls = [];
  const pins = lockPins(target);
  const runner = {
    cancelled: false,
    calls,
    throwIfCancelled() {},
    cancel() {},
    async run(command, args, runOptions = {}) {
      calls.push({ command, args, env: runOptions.env });
      if (options.onRun) {
        options.onRun(command, args, runOptions);
      }
      const out = (stdout) => ({ code: 0, stdout, stderr: '', output: stdout });
      if (command === paths.uvBinary) {
        const [first, second] = args;
        if (first === '--version') {
          return out(`uv ${options.uvVersion || manifest.uv_version} (abc 2026-12-04 aarch64-apple-darwin)\n`);
        }
        if (first === 'python' && second === 'install') {
          const dir = path.join(paths.pythonInstallDir, `cpython-${args[2]}-macos-aarch64-none`, 'bin');
          fs.mkdirSync(dir, { recursive: true });
          fs.writeFileSync(path.join(dir, 'python3'), '');
          return out('');
        }
        if (first === 'venv') {
          writeFakeVenv(second, manifest.python_version);
          return out('');
        }
        if (first === 'pip' && second === 'sync') {
          if (options.syncFails) {
            const error = new Error('uv failed (exit code 2)');
            error.code = 'setup_command_failed';
            error.output = 'error: Failed to fetch: `https://pypi.org/simple/flask/`\n  Caused by: dns error';
            throw error;
          }
          for (const line of ['Resolved 82 packages in 10ms', 'Downloading torch (2.3GiB)', ' Downloaded torch', 'Installed 82 packages in 1s']) {
            runOptions.onLine(line, 'stderr');
          }
          return out('');
        }
        if (first === 'cache') {
          return out('');
        }
        throw new Error(`unexpected uv call ${args.join(' ')}`);
      }
      // The venv's Python: probe or verification.
      const version = fs.readFileSync(command, 'utf-8');
      if (args[1] === '-c' && args.length === 3) {
        if (options.probeFails) {
          throw Object.assign(new Error('Python probe failed'), { code: 'setup_command_failed' });
        }
        return out(`${JSON.stringify({ version, prefix: path.dirname(path.dirname(command)) })}\n`);
      }
      const expect = JSON.parse(args[3]);
      const report = { python: version, packages: {} };
      for (const name of expect.packages) {
        report.packages[name] = pins.get(name) || null;
      }
      if (expect.backend === 'torch') {
        Object.assign(report, {
          torch_cuda: target.cuda_version, cuda_available: true, device_name: 'RTX 3080', device_capability: '8.6',
          arch_list: ['sm_50', 'sm_60', 'sm_70', 'sm_75', 'sm_80', 'sm_86', 'sm_90'], kernel_ok: true
        });
      } else {
        Object.assign(report, { metal: true, mx_sum: 3 });
      }
      if (options.verify) {
        options.verify(report);
      }
      return out(`some import noise\n@@DEEPSEEK_OCR_VERIFY@@${JSON.stringify(report)}\n`);
    }
  };
  return runner;
}

function mlxHardware() {
  return { status: 'supported', target: MLX, gpu: null, displayName: 'Apple Silicon (MLX)', warnings: [] };
}

function cudaHardware(target = CU124_LINUX) {
  return {
    status: 'supported', target, warnings: [],
    gpu: { name: 'RTX 3080', driverVersion: '550.1', computeCapability: '8.6' },
    displayName: `RTX 3080 (${target.display_name})`
  };
}

async function setup(paths, overrides = {}) {
  const statuses = [];
  const logs = [];
  const result = await runManagedSetup({
    paths,
    manifest,
    platform: 'darwin',
    arch: 'arm64',
    hardware: mlxHardware(),
    appVersion: '2.1.0',
    baseEnv: { PATH: '/usr/bin', UV_CONFIG_FILE: '/home/u/uv.toml', UV_LINK_MODE: 'symlink' },
    getFreeBytes: () => 500e9,
    onStatus: (phase, message, progress) => statuses.push({ phase, message, progress }),
    log: (level, message) => logs.push(`${level}: ${message}`),
    ...overrides
  });
  return { result, statuses, logs };
}

test('first run: installs Python, builds the venv in venv.new, verifies, swaps and writes the marker', async (t) => {
  const paths = makePaths(t);
  const runner = fakeRunner(paths, MLX);
  const { result, statuses } = await setup(paths, { runner });
  assert.equal(result.action, 'rebuild');
  assert.equal(result.pythonExecutable, path.join(paths.venvDir, 'bin', 'python'));
  assert.deepEqual(fs.readdirSync(paths.pythonEnvRoot).sort(), ['.setup-complete.json', 'python', 'uv-cache', 'venv']);

  const uvCalls = runner.calls.filter((call) => call.command === paths.uvBinary).map((call) => call.args);
  const install = uvCalls.find((args) => args[0] === 'python');
  assert.deepEqual(install, ['python', 'install', manifest.python_version, '--install-dir', paths.pythonInstallDir, '--no-bin', '--no-registry', '--no-config', '--color', 'never']);
  const venv = uvCalls.find((args) => args[0] === 'venv');
  assert.equal(venv[1], `${paths.venvDir}.new`);
  assert.ok(venv.includes('--relocatable'));
  const sync = uvCalls.find((args) => args[0] === 'pip');
  assert.equal(sync[2], getLockPathFor(MLX));
  for (const flag of ['--require-hashes', '--no-build', '--no-config']) {
    assert.ok(sync.includes(flag), flag);
  }
  // uv's output is parsed for progress: never coloured, whatever FORCE_COLOR says.
  for (const args of uvCalls) {
    assert.equal(args[args.indexOf('--color') + 1], 'never', args.join(' '));
  }
  assert.equal(sync[sync.indexOf('--link-mode') + 1], 'clone');
  assert.equal(sync[sync.indexOf('--python') + 1], path.join(`${paths.venvDir}.new`, 'bin', 'python'));
  assert.equal(sync.includes('--torch-backend'), false);
  // Every uv process ran without the user's uv configuration.
  for (const call of runner.calls.filter((entry) => entry.command === paths.uvBinary)) {
    assert.equal(call.env.UV_CONFIG_FILE, undefined);
    assert.equal(call.env.UV_LINK_MODE, undefined);
    assert.equal(call.env.UV_NO_CONFIG, '1');
  }

  const marker = JSON.parse(fs.readFileSync(paths.setupMarkerPath, 'utf-8'));
  assert.equal(marker.schema, 2);
  assert.equal(marker.status, 'complete');
  assert.equal(marker.lock_hash, lockHash(MLX));
  assert.equal(marker.python_version, manifest.python_version);
  assert.equal(marker.uv_version, manifest.uv_version);
  assert.equal(marker.verification.packages['mlx-vlm'], '0.5.0');

  const progress = statuses.map((status) => status.progress);
  assert.deepEqual(progress, [...progress].sort((a, b) => a - b), 'progress never goes backwards');
  assert.ok(statuses.some((status) => status.message.startsWith('Downloading torch')));
  assert.equal(statuses.at(-1).phase, 'setup-complete');
});

function getLockPathFor(target) {
  return getLockPath(REQUIREMENTS_DIR, target);
}

test('second run reuses the runtime, also after an app version bump', async (t) => {
  const paths = makePaths(t);
  await setup(paths, { runner: fakeRunner(paths, MLX) });
  const runner = fakeRunner(paths, MLX);
  const { result } = await setup(paths, { runner, appVersion: '2.2.0' });
  assert.equal(result.action, 'reuse');
  const uvCalls = runner.calls.filter((call) => call.command === paths.uvBinary).map((call) => call.args[0]);
  assert.deepEqual(uvCalls, ['--version']);
});

test('a changed lock syncs in place and keeps the venv', async (t) => {
  const paths = makePaths(t);
  await setup(paths, { runner: fakeRunner(paths, MLX) });
  const marker = JSON.parse(fs.readFileSync(paths.setupMarkerPath, 'utf-8'));
  fs.writeFileSync(paths.setupMarkerPath, JSON.stringify({ ...marker, lock_hash: 'previous-lock' }));
  fs.writeFileSync(path.join(paths.venvDir, 'keep-me'), 'x');
  const runner = fakeRunner(paths, MLX);
  const { result, statuses } = await setup(paths, { runner });
  assert.equal(result.action, 'sync');
  const sync = runner.calls.find((call) => call.args[0] === 'pip').args;
  assert.equal(sync[sync.indexOf('--python') + 1], path.join(paths.venvDir, 'bin', 'python'));
  assert.equal(runner.calls.some((call) => call.args[0] === 'venv' || call.args[0] === 'python'), false);
  assert.ok(fs.existsSync(path.join(paths.venvDir, 'keep-me')));
  assert.equal(JSON.parse(fs.readFileSync(paths.setupMarkerPath, 'utf-8')).lock_hash, lockHash(MLX));
  assert.ok(statuses.some((status) => /dependency lock changed/.test(status.message)));
});

test('an in-place update that leaves a broken runtime makes the next attempt rebuild', async (t) => {
  const paths = makePaths(t);
  await setup(paths, { runner: fakeRunner(paths, MLX) });
  const marker = JSON.parse(fs.readFileSync(paths.setupMarkerPath, 'utf-8'));
  fs.writeFileSync(paths.setupMarkerPath, JSON.stringify({ ...marker, lock_hash: 'previous-lock' }));
  await assert.rejects(
    setup(paths, { runner: fakeRunner(paths, MLX, { verify: (report) => { report.packages['mlx-vlm'] = null; } }) }),
    (error) => error.code === 'runtime_verification_failed' && /Restart OCR engine to rebuild/.test(error.hint)
  );
  assert.equal(JSON.parse(fs.readFileSync(paths.setupMarkerPath, 'utf-8')).status, 'needs_repair');
  const { result } = await setup(paths, { runner: fakeRunner(paths, MLX) });
  assert.equal(result.action, 'rebuild');
});

test('a working venv whose marker was removed by the data-root move is synced, not rebuilt', async (t) => {
  const paths = makePaths(t);
  await setup(paths, { runner: fakeRunner(paths, MLX) });
  fs.rmSync(paths.setupMarkerPath);
  const runner = fakeRunner(paths, MLX);
  const { result } = await setup(paths, { runner });
  assert.equal(result.action, 'sync');
});

test('a failed rebuild keeps the working venv and its marker', async (t) => {
  const paths = makePaths(t);
  await setup(paths, { runner: fakeRunner(paths, MLX) });
  const before = fs.readFileSync(paths.setupMarkerPath, 'utf-8');
  // An old Python forces a rebuild; the sync then fails.
  fs.writeFileSync(path.join(paths.venvDir, 'bin', 'python'), '3.11.11');
  await assert.rejects(setup(paths, { runner: fakeRunner(paths, MLX, { syncFails: true }) }), (error) => {
    assert.equal(error.stage, 'setup');
    assert.equal(error.code, 'network_error');
    assert.match(error.hint, /internet connection/);
    assert.match(error.stderrTail, /dns error/);
    return true;
  });
  assert.equal(fs.readFileSync(path.join(paths.venvDir, 'bin', 'python'), 'utf-8'), '3.11.11');
  assert.equal(fs.existsSync(`${paths.venvDir}.new`), false);
  assert.equal(fs.readFileSync(paths.setupMarkerPath, 'utf-8'), before);
});

test('a verification failure in a rebuild keeps the old venv', async (t) => {
  const paths = makePaths(t);
  writeFakeVenv(paths.venvDir, '3.11.11');
  await assert.rejects(
    setup(paths, { runner: fakeRunner(paths, MLX, { verify: (report) => { report.packages.transformers = '5.0.0'; } }) }),
    (error) => error.code === 'runtime_verification_failed' && /transformers is 5\.0\.0, the lock pins 4\.46\.3/.test(error.message)
  );
  assert.equal(fs.readFileSync(path.join(paths.venvDir, 'bin', 'python'), 'utf-8'), '3.11.11');
  assert.equal(fs.existsSync(paths.setupMarkerPath), false);
});

test('unsupported hardware is refused before anything is downloaded or created', async (t) => {
  const paths = makePaths(t);
  const runner = fakeRunner(paths, MLX);
  const hardware = { status: 'unsupported', code: 'unsupported_hardware', reason: 'intel_mac', message: 'This Mac has an Intel processor. DeepSeek OCR supports ...' };
  await assert.rejects(setup(paths, { runner, hardware }), (error) => {
    assert.equal(error.code, 'unsupported_hardware');
    assert.equal(error.stage, 'setup');
    assert.match(error.message, /Intel processor/);
    return true;
  });
  assert.equal(runner.calls.length, 0);
  assert.equal(fs.existsSync(paths.pythonEnvRoot), false);
});

test('Windows without the VC++ runtime is refused before the CUDA download', async (t) => {
  const paths = makePaths(t);
  const runner = fakeRunner(paths, CU124_WINDOWS);
  const systemRoot = path.join(paths.root, 'Windows');
  await assert.rejects(
    setup(paths, { runner, platform: 'win32', arch: 'x64', hardware: cudaHardware(CU124_WINDOWS), baseEnv: { SystemRoot: systemRoot } }),
    (error) => error.code === 'vcredist_missing' && /vc_redist\.x64\.exe/.test(error.message)
  );
  assert.equal(runner.calls.length, 0);
});

test('not enough disk space stops setup with a clear message', async (t) => {
  const paths = makePaths(t);
  await assert.rejects(
    setup(paths, { runner: fakeRunner(paths, MLX), getFreeBytes: () => 300e6 }),
    (error) => error.code === 'insufficient_disk_space' && /needs about 1\.7 GB/.test(error.message)
  );
  assert.equal(fs.existsSync(paths.venvDir), false);
});

test('a bundled uv of the wrong version is reported, not used', async (t) => {
  const paths = makePaths(t);
  const runner = fakeRunner(paths, MLX, { uvVersion: '0.6.6' });
  await assert.rejects(setup(paths, { runner }), (error) => error.code === 'runtime_invalid' && /0\.6\.6/.test(error.message));
  assert.deepEqual(runner.calls.map((call) => call.args[0]), ['--version']);
});

test('CUDA targets sync with the torch backend and check the CUDA build', async (t) => {
  const paths = makePaths(t);
  const runner = fakeRunner(paths, CU124_LINUX);
  const { result } = await setup(paths, { runner, platform: 'linux', arch: 'x64', hardware: cudaHardware() });
  assert.equal(result.target.id, 'cuda-cu124');
  const sync = runner.calls.find((call) => call.args[0] === 'pip').args;
  assert.equal(sync[sync.indexOf('--torch-backend') + 1], 'cu124');
  assert.equal(sync[sync.indexOf('--link-mode') + 1], 'hardlink');
  const marker = JSON.parse(fs.readFileSync(paths.setupMarkerPath, 'utf-8'));
  assert.equal(marker.compute_capability, '8.6');
  assert.equal(marker.verification.cuda_available, true);
});

test('a GPU the installed torch has no kernels for fails verification as unsupported_hardware', async (t) => {
  const paths = makePaths(t);
  const runner = fakeRunner(paths, CU124_LINUX, {
    verify: (report) => { report.device_capability = '12.0'; report.device_name = 'RTX 5090'; }
  });
  await assert.rejects(
    setup(paths, { runner, platform: 'linux', arch: 'x64', hardware: cudaHardware() }),
    (error) => error.code === 'unsupported_hardware' && /RTX 5090 \(compute capability 12\.0\) is not supported/.test(error.message)
  );
});

test('a GPU query that timed out keeps the installed target', async (t) => {
  const paths = makePaths(t);
  await setup(paths, { runner: fakeRunner(paths, CU124_LINUX), platform: 'linux', arch: 'x64', hardware: cudaHardware() });
  const unknown = { status: 'unknown', message: 'The NVIDIA GPU could not be queried (nvidia-smi did not answer within 10 s).' };
  const { result, logs } = await setup(paths, { runner: fakeRunner(paths, CU124_LINUX), platform: 'linux', arch: 'x64', hardware: unknown });
  assert.equal(result.action, 'reuse');
  assert.equal(result.target.id, 'cuda-cu124');
  assert.ok(logs.some((line) => /Keeping the installed runtime target cuda-cu124/.test(line)));
});

test('a GPU query that failed on first run is an error, not a CPU fallback', async (t) => {
  const paths = makePaths(t);
  const unknown = { status: 'unknown', message: 'The NVIDIA GPU could not be queried (nvidia-smi failed).' };
  await assert.rejects(
    setup(paths, { runner: fakeRunner(paths, CU124_LINUX), platform: 'linux', arch: 'x64', hardware: unknown }),
    (error) => error.code === 'gpu_detection_failed' && /nvidia-smi should list the GPU/.test(error.hint)
  );
});

function unreadableCcHardware(gpuCount = 1) {
  // What lib/gpu-target.js returns when a current driver does not report the
  // compute capability (a glitch, or a virtual GPU).
  return {
    status: 'unknown',
    reason: 'compute_capability_unknown',
    gpu: { name: 'NVIDIA GeForce RTX 5090', driverVersion: '576.02', computeCapability: null, uuid: 'GPU-5090' },
    gpuCount,
    fallbackTarget: CU124_LINUX,
    message: 'The NVIDIA GPU could not be identified (nvidia-smi did not report the compute capability).'
  };
}

test('an unreadable compute capability keeps an installed cu128 runtime instead of syncing it to cu124', async (t) => {
  const paths = makePaths(t);
  const blackwell = {
    status: 'supported', target: CU128_LINUX, warnings: [], gpuCount: 1,
    gpu: { name: 'NVIDIA GeForce RTX 5090', driverVersion: '576.02', computeCapability: '12.0', uuid: 'GPU-5090' },
    displayName: `NVIDIA GeForce RTX 5090 (${CU128_LINUX.display_name})`
  };
  await setup(paths, { runner: fakeRunner(paths, CU128_LINUX), platform: 'linux', arch: 'x64', hardware: blackwell });
  const runner = fakeRunner(paths, CU128_LINUX);
  const { result, logs } = await setup(paths, { runner, platform: 'linux', arch: 'x64', hardware: unreadableCcHardware() });
  assert.equal(result.action, 'reuse');
  assert.equal(result.target.id, 'cuda-cu128');
  assert.equal(runner.calls.some((call) => call.args[0] === 'pip'), false, 'no sync to another target');
  assert.ok(logs.some((line) => /Keeping the installed runtime target cuda-cu128/.test(line)));
  assert.equal(JSON.parse(fs.readFileSync(paths.setupMarkerPath, 'utf-8')).gpu_target, 'cuda-cu128');
});

test('an unreadable compute capability on a first install uses the fallback target with a warning', async (t) => {
  const paths = makePaths(t);
  const { result } = await setup(paths, {
    runner: fakeRunner(paths, CU124_LINUX), platform: 'linux', arch: 'x64', hardware: unreadableCcHardware()
  });
  assert.equal(result.action, 'rebuild');
  assert.equal(result.target.id, 'cuda-cu124');
  assert.match(result.warnings.join(' '), /could not be identified.*verification checks/);
  // Without a fallback (driver too old for every target) it is an error.
  const noFallback = { ...unreadableCcHardware(), fallbackTarget: null };
  const fresh = makePaths(t);
  await assert.rejects(
    setup(fresh, { runner: fakeRunner(fresh, CU124_LINUX), platform: 'linux', arch: 'x64', hardware: noFallback }),
    (error) => error.code === 'gpu_detection_failed'
  );
});

test('with several GPUs, verification and the backend use the GPU the target was chosen for', async (t) => {
  const paths = makePaths(t);
  const hardware = { ...cudaHardware(), gpuCount: 2, gpu: { ...cudaHardware().gpu, uuid: 'GPU-3080' } };
  const runner = fakeRunner(paths, CU124_LINUX);
  const { result } = await setup(paths, { runner, platform: 'linux', arch: 'x64', hardware });
  assert.equal(result.cudaVisibleDevices, 'GPU-3080');
  const verify = runner.calls.find((call) => call.args[1] === '-c' && call.args.length === 4);
  assert.equal(verify.env.CUDA_VISIBLE_DEVICES, 'GPU-3080');
  // The reuse path reports the pin too, so every launch pins the same GPU.
  const again = await setup(paths, { runner: fakeRunner(paths, CU124_LINUX), platform: 'linux', arch: 'x64', hardware });
  assert.equal(again.result.action, 'reuse');
  assert.equal(again.result.cudaVisibleDevices, 'GPU-3080');
  // A CUDA_VISIBLE_DEVICES the user set wins; one GPU needs no pin.
  const userChoice = await setup(paths, {
    runner: fakeRunner(paths, CU124_LINUX), platform: 'linux', arch: 'x64', hardware, baseEnv: { PATH: '/usr/bin', CUDA_VISIBLE_DEVICES: '1' }
  });
  assert.equal(userChoice.result.cudaVisibleDevices, null);
  const single = await setup(paths, { runner: fakeRunner(paths, CU124_LINUX), platform: 'linux', arch: 'x64', hardware: cudaHardware() });
  assert.equal(single.result.cudaVisibleDevices, null);
});

const FLASK_MISSING = "Traceback (most recent call last):\n  File \"/app/backend/ocr_server.py\", line 21\nModuleNotFoundError: No module named 'flask'";

test('markRuntimeForRepair makes the next setup rebuild', async (t) => {
  const paths = makePaths(t);
  await setup(paths, { runner: fakeRunner(paths, MLX) });
  assert.deepEqual(markRuntimeForRepair(paths.setupMarkerPath, { importText: FLASK_MISSING }), { marked: true, reason: 'marked', module: 'flask' });
  assert.equal(JSON.parse(fs.readFileSync(paths.setupMarkerPath, 'utf-8')).status, 'needs_repair');
  const { result } = await setup(paths, { runner: fakeRunner(paths, MLX) });
  assert.equal(result.action, 'rebuild');
  assert.equal(markRuntimeForRepair(path.join(paths.root, 'missing.json')).reason, 'no_marker');
});

test('a backend import failure triggers at most one repair rebuild per lock', async (t) => {
  const paths = makePaths(t);
  await setup(paths, { runner: fakeRunner(paths, MLX) });
  assert.equal(markRuntimeForRepair(paths.setupMarkerPath, { importText: FLASK_MISSING }).marked, true);
  await setup(paths, { runner: fakeRunner(paths, MLX) });
  const repaired = JSON.parse(fs.readFileSync(paths.setupMarkerPath, 'utf-8'));
  assert.equal(repaired.status, 'complete');
  assert.equal(repaired.repaired_lock_hash, lockHash(MLX));
  // The rebuilt runtime still does not import: no second rebuild on Retry.
  const again = markRuntimeForRepair(paths.setupMarkerPath, { importText: FLASK_MISSING });
  assert.deepEqual(again, { marked: false, reason: 'already_repaired', module: 'flask' });
  assert.equal(JSON.parse(fs.readFileSync(paths.setupMarkerPath, 'utf-8')).status, 'complete');
  const { result } = await setup(paths, { runner: fakeRunner(paths, MLX) });
  assert.equal(result.action, 'reuse');
  // An in-place update for the same lock (here: another uv) keeps the record.
  fs.writeFileSync(paths.setupMarkerPath, JSON.stringify({ ...repaired, uv_version: '0.13.12' }));
  await setup(paths, { runner: fakeRunner(paths, MLX) });
  assert.equal(JSON.parse(fs.readFileSync(paths.setupMarkerPath, 'utf-8')).repaired_lock_hash, lockHash(MLX));
  // The forced rebuild the error suggests (delete the venv) keeps it too.
  fs.rmSync(paths.venvDir, { recursive: true, force: true });
  const forced = await setup(paths, { runner: fakeRunner(paths, MLX) });
  assert.equal(forced.result.action, 'rebuild');
  assert.equal(JSON.parse(fs.readFileSync(paths.setupMarkerPath, 'utf-8')).repaired_lock_hash, lockHash(MLX));
  // A new lock (app update) may be repaired once again.
  const marker = JSON.parse(fs.readFileSync(paths.setupMarkerPath, 'utf-8'));
  fs.writeFileSync(paths.setupMarkerPath, JSON.stringify({ ...marker, lock_hash: 'next-lock' }));
  assert.equal(markRuntimeForRepair(paths.setupMarkerPath, { importText: FLASK_MISSING }).marked, true);
});

test('an import failure in the app\'s own modules never marks the runtime for repair', async (t) => {
  const paths = makePaths(t);
  await setup(paths, { runner: fakeRunner(paths, MLX) });
  const appModules = listAppModules(path.join(ROOT, 'backend'));
  for (const text of [
    "ModuleNotFoundError: No module named 'backend.ocr_helpers'",
    "ImportError: cannot import name 'run_server' from 'ocr_server' (/app/backend/ocr_server.py)",
    "ImportError: cannot import name 'x' from partially initialized module 'mcp_server' (most likely due to a circular import)"
  ]) {
    const result = markRuntimeForRepair(paths.setupMarkerPath, { importText: text, appModules });
    assert.equal(result.reason, 'app_code', text);
  }
  assert.equal(JSON.parse(fs.readFileSync(paths.setupMarkerPath, 'utf-8')).status, 'complete');
});

test('failedImportModule and listAppModules', () => {
  assert.equal(failedImportModule("ModuleNotFoundError: No module named 'mlx_vlm.models.deepseekocr_2'"), 'mlx_vlm');
  assert.equal(failedImportModule("ImportError: cannot import name 'AutoModel' from 'transformers' (/v/lib/transformers/__init__.py)"), 'transformers');
  assert.equal(failedImportModule('ImportError: DLL load failed while importing _C: The specified module could not be found.'), '_C');
  assert.equal(failedImportModule('The OCR backend could not load its Python packages'), null);
  // The last naming line wins (the final exception of a chained traceback).
  assert.equal(failedImportModule("No module named 'a'\nduring handling...\nNo module named 'flask'"), 'flask');
  const names = listAppModules(path.join(ROOT, 'backend'));
  for (const name of ['backend', 'ocr_server', 'mcp_server']) {
    assert.ok(names.has(name), name);
  }
  assert.equal(names.has('__init__'), true);
  assert.equal(names.has('flask'), false);
  assert.deepEqual([...listAppModules(path.join(ROOT, 'no-such-dir'))], ['backend']);
});

test('a broken venv (interpreter does not start) is rebuilt', async (t) => {
  const paths = makePaths(t);
  await setup(paths, { runner: fakeRunner(paths, MLX) });
  const { result } = await setup(paths, { runner: fakeRunner(paths, MLX, { probeFails: true }) });
  assert.equal(result.action, 'rebuild');
});

test('the legacy <userData>/python_env is removed only after a successful setup', async (t) => {
  const paths = makePaths(t);
  fs.mkdirSync(path.join(paths.legacyPythonEnvRoot, 'venv'), { recursive: true });
  await assert.rejects(setup(paths, { runner: fakeRunner(paths, MLX, { syncFails: true }) }));
  assert.ok(fs.existsSync(paths.legacyPythonEnvRoot));
  await setup(paths, { runner: fakeRunner(paths, MLX) });
  assert.equal(fs.existsSync(paths.legacyPythonEnvRoot), false);
});

/** dist-info folders for every pin of `target`'s lock, with `changes` applied. */
function writeInstalledPins(venvDir, target, changes = {}) {
  const site = path.join(venvDir, 'lib', 'python3.11', 'site-packages');
  fs.rmSync(site, { recursive: true, force: true });
  for (const [name, version] of lockPins(target)) {
    const installed = name in changes ? changes[name] : version;
    if (installed) {
      fs.mkdirSync(path.join(site, `${name.replace(/-/g, '_')}-${installed}.dist-info`), { recursive: true });
    }
  }
}

test('an in-place update that replaces torch checks for the download size first', async (t) => {
  const paths = makePaths(t);
  const linux = { platform: 'linux', arch: 'x64', hardware: cudaHardware() };
  await setup(paths, { runner: fakeRunner(paths, CU124_LINUX), ...linux });
  const marker = JSON.parse(fs.readFileSync(paths.setupMarkerPath, 'utf-8'));
  fs.writeFileSync(paths.setupMarkerPath, JSON.stringify({ ...marker, lock_hash: 'previous-lock' }));

  // The new lock moves torch: about the whole CUDA download is needed.
  writeInstalledPins(paths.venvDir, CU124_LINUX, { torch: '2.5.1+cu124' });
  const runner = fakeRunner(paths, CU124_LINUX);
  await assert.rejects(setup(paths, { runner, ...linux, getFreeBytes: () => 2e9 }), (error) => {
    assert.equal(error.code, 'insufficient_disk_space');
    assert.match(error.message, /needs about 3\.7 GB/);
    return true;
  });
  assert.equal(runner.calls.some((call) => call.args[0] === 'pip'), false, 'nothing was changed');
  assert.equal(JSON.parse(fs.readFileSync(paths.setupMarkerPath, 'utf-8')).status, 'complete');

  // Only small packages change: the same free space is enough.
  writeInstalledPins(paths.venvDir, CU124_LINUX, { certifi: '2026.5.20', transformers: null });
  const { result } = await setup(paths, { runner: fakeRunner(paths, CU124_LINUX), ...linux, getFreeBytes: () => 2e9 });
  assert.equal(result.action, 'sync');
});

test('setup records its running children in the setup lock', async (t) => {
  const paths = makePaths(t);
  const seen = [];
  let nextPid = 7000;
  const onRun = (command, args, runOptions) => {
    if (args[0] !== 'pip') {
      return;
    }
    const pid = nextPid++;
    if (runOptions.onSpawn) {
      runOptions.onSpawn({ pid, command });
      seen.push(JSON.parse(fs.readFileSync(path.join(paths.pythonEnvRoot, '.setup.lock'), 'utf-8')).children);
      runOptions.onExit({ pid, command });
    } else {
      seen.push(null);
    }
  };
  await setup(paths, { runner: fakeRunner(paths, MLX, { onRun }) });
  assert.deepEqual(seen, [[{ pid: 7000, command: paths.uvBinary }]]);
  assert.equal(fs.existsSync(path.join(paths.pythonEnvRoot, '.setup.lock')), false, 'released');
});

test('estimateSyncBytes', () => {
  const pins = lockPins(CU124_LINUX);
  const same = new Map(pins);
  assert.equal(estimateSyncBytes({ target: CU124_LINUX, pins, installed: same }), 0);
  assert.equal(estimateSyncBytes({ target: CU124_LINUX, pins, installed: null }), CU124_LINUX.download_bytes);
  const nvidia = [...pins.keys()].find((name) => name.startsWith('nvidia-'));
  assert.ok(nvidia, 'the Linux CUDA lock pins nvidia-* libraries');
  assert.equal(estimateSyncBytes({ target: CU124_LINUX, pins, installed: new Map([...same, [nvidia, '0']]) }), CU124_LINUX.download_bytes);
  const small = estimateSyncBytes({ target: CU124_LINUX, pins, installed: new Map([...same, ['certifi', '2026.5.20']]) });
  assert.ok(small > 0 && small < CU124_LINUX.download_bytes);
  // MLX downloads are small anyway: a small change never needs more than a large one.
  const mlxPins = lockPins(MLX);
  assert.ok(estimateSyncBytes({ target: MLX, pins: mlxPins, installed: new Map([...mlxPins, ['certifi', '1']]) }) <= MLX.download_bytes);
});

test('a leftover pre-2.1 python_env is also removed when the runtime is reused', async (t) => {
  const paths = makePaths(t);
  await setup(paths, { runner: fakeRunner(paths, MLX) });
  // The cleanup after the first setup failed (e.g. a file locked by antivirus).
  fs.mkdirSync(path.join(paths.legacyPythonEnvRoot, 'venv'), { recursive: true });
  const { result } = await setup(paths, { runner: fakeRunner(paths, MLX) });
  assert.equal(result.action, 'reuse');
  assert.equal(fs.existsSync(paths.legacyPythonEnvRoot), false);
});

test('evaluateVerification: CUDA unavailable is a warning, a CPU torch build is an error', () => {
  const pins = lockPins(CU124_LINUX);
  const packages = { transformers: pins.get('transformers'), certifi: pins.get('certifi'), torch: pins.get('torch'), torchvision: pins.get('torchvision') };
  const base = { python: manifest.python_version, packages };
  const offline = evaluateVerification({ report: { ...base, torch_cuda: '12.4', cuda_available: false }, target: CU124_LINUX, pins, manifest });
  assert.deepEqual(offline.errors, []);
  assert.match(offline.warnings[0], /torch\.cuda\.is_available\(\) is False/);
  const cpu = evaluateVerification({ report: { ...base, torch_cuda: null, cuda_available: false }, target: CU124_LINUX, pins, manifest });
  assert.match(cpu.errors[0], /built for CUDA none, expected 12\.4/);
});

test('resolveTarget and toSetupError', () => {
  assert.throws(
    () => resolveTarget({ hardware: { status: 'unsupported', code: 'unsupported_hardware', message: 'nope' }, manifest, platform: 'linux', arch: 'x64', marker: null, log: () => {} }),
    (error) => error.code === 'unsupported_hardware' && error.stage === 'setup'
  );
  assert.equal(toSetupError(new SetupCancelledError(), 'x').code, 'setup_cancelled');
  const tls = toSetupError(Object.assign(new Error('uv failed'), { output: 'invalid peer certificate: UnknownIssuer' }), 'Installing');
  assert.equal(tls.code, 'tls_error');
  assert.match(tls.message, /^Installing failed: invalid peer certificate/);
  const locked = toSetupError(Object.assign(new Error('Another DeepSeek OCR process'), { code: 'setup_locked' }), 'Setup');
  assert.equal(locked.code, 'setup_locked');
});

test('estimateSetupNeeds counts what is still missing', () => {
  const fresh = estimateSetupNeeds({ manifest, target: MLX, setupDone: false, modelPresent: false });
  assert.ok(fresh.downloadBytes > MLX.model_bytes);
  assert.ok(fresh.requiredBytes > MLX.install_bytes + MLX.model_bytes);
  const done = estimateSetupNeeds({ manifest, target: MLX, setupDone: true, modelPresent: true });
  assert.equal(done.downloadBytes, 0);
  assert.equal(estimateSetupNeeds({ manifest, target: null }), null);
});
