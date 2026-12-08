'use strict';

const assert = require('node:assert/strict');
const { EventEmitter } = require('node:events');
const path = require('node:path');
const { PassThrough } = require('node:stream');
const test = require('node:test');

const {
  FALLBACK_QUERY,
  PRIMARY_QUERY,
  archListSupports,
  cudaDevicePin,
  detectHardwareTarget,
  nvidiaSmiCandidates,
  parseNvidiaSmiCsv,
  queryNvidiaGpus,
  runWithTimeout,
  selectCudaTarget
} = require('../../lib/gpu-target');
const { loadRuntimeManifest } = require('../../lib/runtime-manifest');

const manifest = loadRuntimeManifest(path.resolve(__dirname, '..', '..', 'requirements'));

/**
 * A fake child_process.spawn. `script(command, args)` returns one of
 *   { stdout, code }   exit with that output
 *   { enoent: true }   command not found
 *   { hang: true }     never exits (and ignores kill)
 */
function fakeSpawn(script) {
  const calls = [];
  const spawnFn = (command, args, options = {}) => {
    calls.push({ command, args, cwd: options.cwd });
    const child = new EventEmitter();
    child.stdout = new PassThrough();
    child.stderr = new PassThrough();
    child.killed = false;
    child.kill = () => { child.killed = true; return true; };
    child.unref = () => {};
    const outcome = script(command, args);
    setImmediate(() => {
      if (outcome.enoent) {
        const error = new Error(`spawn ${command} ENOENT`);
        error.code = 'ENOENT';
        child.emit('error', error);
        return;
      }
      if (outcome.hang) {
        return;
      }
      child.stdout.end(outcome.stdout || '');
      child.stderr.end(outcome.stderr || '');
      setImmediate(() => child.emit('close', outcome.code ?? 0));
    });
    return child;
  };
  return { spawnFn, calls };
}

const isPrimary = (args) => args[0] === PRIMARY_QUERY[0];
const isFallback = (args) => args[0] === FALLBACK_QUERY[0];

async function detect({ platform = 'linux', script, timeoutMs = 200 }) {
  const { spawnFn, calls } = fakeSpawn(script);
  const result = await detectHardwareTarget({
    platform,
    arch: 'x64',
    osRelease: '6.8.0',
    manifest,
    env: {},
    queryGpus: (options) => queryNvidiaGpus({ ...options, spawnFn, timeoutMs })
  });
  return { result, calls };
}

test('parseNvidiaSmiCsv reads name, driver and compute capability', () => {
  const gpus = parseNvidiaSmiCsv('NVIDIA GeForce RTX 4090, 560.35.03, 8.9\nTesla T4, 535.104.05, 7.5\n\n', { withComputeCap: true });
  assert.deepEqual(gpus, [
    { name: 'NVIDIA GeForce RTX 4090', driverVersion: '560.35.03', computeCapability: '8.9', uuid: null },
    { name: 'Tesla T4', driverVersion: '535.104.05', computeCapability: '7.5', uuid: null }
  ]);
  assert.deepEqual(parseNvidiaSmiCsv('GeForce GTX 1080, 470.82\r\n', { withComputeCap: false }), [
    { name: 'GeForce GTX 1080', driverVersion: '470.82', computeCapability: null, uuid: null }
  ]);
  assert.deepEqual(parseNvidiaSmiCsv('Field "compute_cap" is not a valid field to query.', { withComputeCap: true }), []);
  assert.deepEqual(parseNvidiaSmiCsv('NVIDIA A100, 550.54.15, [N/A]', { withComputeCap: true })[0].computeCapability, null);
});

test('RTX 4090 (Ada, cc 8.9) maps to cu124', async () => {
  const { result } = await detect({ script: () => ({ stdout: 'NVIDIA GeForce RTX 4090, 560.35.03, 8.9\n' }) });
  assert.equal(result.status, 'supported');
  assert.equal(result.target.id, 'cuda-cu124');
  assert.equal(result.target.lock, 'locks/torch-cu124-linux-x64.txt');
  assert.equal(result.displayName, 'NVIDIA GeForce RTX 4090 (NVIDIA CUDA 12.4)');
});

test('Blackwell (RTX 5090, cc 12.0; B200, cc 10.0) maps to cu128', async () => {
  for (const [line, platform] of [['NVIDIA GeForce RTX 5090, 576.02, 12.0', 'win32'], ['NVIDIA B200, 570.86.15, 10.0', 'linux']]) {
    const { result } = await detect({ platform, script: () => ({ stdout: `${line}\n` }) });
    assert.equal(result.status, 'supported', line);
    assert.equal(result.target.id, 'cuda-cu128', line);
  }
});

test('pre-Turing GPUs stay on cu124: Pascal 6.0 and 6.1, Volta 7.0', async () => {
  for (const cc of ['6.0', '6.1', '7.0']) {
    const { result } = await detect({ script: () => ({ stdout: `GPU, 550.120, ${cc}\n` }) });
    assert.equal(result.target.id, 'cuda-cu124', cc);
  }
});

test('Maxwell (cc 5.x) is refused before any download: the backend would not load the model', async () => {
  for (const cc of ['5.0', '5.2', '5.3']) {
    const { result } = await detect({ script: () => ({ stdout: `NVIDIA GeForce GTX 980, 550.120, ${cc}\n` }) });
    assert.equal(result.status, 'unsupported', cc);
    assert.equal(result.code, 'unsupported_hardware', cc);
    assert.equal(result.reason, 'gpu_too_old', cc);
    assert.match(result.message, /needs compute capability 6\.0 or higher/);
  }
});

test('Kepler (cc 3.7) and an unknown future architecture (cc 13.0) are refused with unsupported_hardware', async () => {
  const kepler = (await detect({ script: () => ({ stdout: 'Tesla K80, 470.256.02, 3.7\n' }) })).result;
  assert.equal(kepler.status, 'unsupported');
  assert.equal(kepler.code, 'unsupported_hardware');
  assert.equal(kepler.reason, 'gpu_too_old');
  assert.match(kepler.message, /Tesla K80 \(compute capability 3\.7\) is too old/);
  assert.match(kepler.message, /DeepSeek OCR supports Apple Silicon Macs/);
  const future = (await detect({ script: () => ({ stdout: 'NVIDIA Future, 600.1, 13.0\n' }) })).result;
  assert.equal(future.reason, 'gpu_too_new');
});

test('a driver below the target minimum is refused with an update instruction', async () => {
  const cu124Linux = (await detect({ script: () => ({ stdout: 'NVIDIA GeForce RTX 3080, 520.61.05, 8.6\n' }) })).result;
  assert.equal(cu124Linux.reason, 'driver_too_old');
  assert.match(cu124Linux.message, /driver 520\.61\.05 is too old .* needs driver 525\.60\.13 or newer/);
  const cu124Windows = (await detect({ platform: 'win32', script: () => ({ stdout: 'NVIDIA GeForce RTX 3080, 527.37, 8.6\n' }) })).result;
  assert.equal(cu124Windows.reason, 'driver_too_old');
  const blackwellOld = (await detect({ platform: 'win32', script: () => ({ stdout: 'NVIDIA GeForce RTX 5080, 566.36, 12.0\n' }) })).result;
  assert.equal(blackwellOld.reason, 'driver_too_old');
  assert.match(blackwellOld.message, /570\.65/);
  const exact = (await detect({ script: () => ({ stdout: 'NVIDIA GeForce RTX 3080, 525.60.13, 8.6\n' }) })).result;
  assert.equal(exact.status, 'supported');
});

test('drivers without the compute_cap field fall back to name,driver_version', async () => {
  const { result, calls } = await detect({
    script: (command, args) => (isPrimary(args)
      ? { stdout: 'Field "compute_cap" is not a valid field to query.\n', code: 2 }
      : { stdout: 'GeForce GTX 1080, 470.82.01\n' })
  });
  assert.deepEqual(calls.map((call) => isFallback(call.args)), [false, true]);
  // R470 is below every target's minimum, so it is refused with a driver message.
  assert.equal(result.status, 'unsupported');
  assert.equal(result.reason, 'driver_too_old');
});

test('a current driver that does not report the compute capability is unknown, with cu124 only as a first-install fallback', () => {
  // A driver >= R510 knows compute_cap: not getting it is a glitch (or a
  // virtual GPU), and the GPU may be a Blackwell on a working cu128 runtime.
  const blackwell = selectCudaTarget({
    gpus: [{ name: 'NVIDIA GeForce RTX 5090', driverVersion: '576.02', computeCapability: null, uuid: null }],
    manifest,
    platform: 'win32',
    arch: 'x64'
  });
  assert.equal(blackwell.status, 'unknown');
  assert.equal(blackwell.reason, 'compute_capability_unknown');
  assert.equal(blackwell.target, undefined);
  assert.equal(blackwell.fallbackTarget.id, 'cuda-cu124');
  assert.match(blackwell.message, /could not be identified .*RTX 5090 \(driver 576\.02\)/);
  // Too old even for the lowest target: no fallback.
  const old = selectCudaTarget({
    gpus: [{ name: 'GeForce GTX 1080', driverVersion: '515.105.01', computeCapability: null }],
    manifest,
    platform: 'linux',
    arch: 'x64'
  });
  assert.equal(old.status, 'unknown');
  assert.equal(old.fallbackTarget, null);
});

test('compute_cap reported as [N/A] by a current driver makes detection unknown, not cu124', async () => {
  const { result } = await detect({ platform: 'win32', script: () => ({ stdout: 'NVIDIA GeForce RTX 5090, 576.02, [N/A], GPU-5b7d1c4e-0000-1111-2222-333344445555\n' }) });
  assert.equal(result.status, 'unknown');
  assert.equal(result.fallbackTarget.id, 'cuda-cu124');
  assert.equal(result.gpu.uuid, 'GPU-5b7d1c4e-0000-1111-2222-333344445555');
});

test('the primary query failing on a current driver falls back without compute_cap and stays unknown', async () => {
  const { result, calls } = await detect({
    script: (command, args) => (isPrimary(args)
      ? { stdout: '', stderr: 'Unable to determine the device handle for GPU0000:01:00.0: Unknown Error', code: 15 }
      : { stdout: 'NVIDIA GeForce RTX 5080, 575.64.03, GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee\n' })
  });
  assert.deepEqual(calls.map((call) => isFallback(call.args)), [false, true]);
  assert.equal(result.status, 'unknown');
  assert.equal(result.reason, 'compute_capability_unknown');
});

test('parseNvidiaSmiCsv reads the GPU uuid from either query', () => {
  const [primary] = parseNvidiaSmiCsv('NVIDIA GeForce RTX 4090, 560.35.03, 8.9, GPU-8932f937-d72c-4106-c12f-20bd9faed9f6', { withComputeCap: true });
  assert.equal(primary.uuid, 'GPU-8932f937-d72c-4106-c12f-20bd9faed9f6');
  assert.equal(primary.computeCapability, '8.9');
  const [fallback] = parseNvidiaSmiCsv('GeForce GTX 1080, 470.82.01, GPU-1b2c3d4e-0000-1111-2222-333344445555', { withComputeCap: false });
  assert.equal(fallback.uuid, 'GPU-1b2c3d4e-0000-1111-2222-333344445555');
  assert.equal(fallback.computeCapability, null);
  assert.equal(parseNvidiaSmiCsv('Tesla T4, 535.104.05, 7.5, [N/A]', { withComputeCap: true })[0].uuid, null);
  assert.ok(PRIMARY_QUERY[0].endsWith(',uuid') && FALLBACK_QUERY[0].endsWith(',uuid'));
});

test('cudaDevicePin pins the chosen GPU by uuid only when there are several and the user did not choose', () => {
  const gpu = { name: 'NVIDIA GeForce RTX 5090', driverVersion: '576.02', computeCapability: '12.0', uuid: 'GPU-5090' };
  assert.equal(cudaDevicePin({ hardware: { status: 'supported', gpu, gpuCount: 2 }, env: {} }), 'GPU-5090');
  assert.equal(cudaDevicePin({ hardware: { status: 'supported', gpu, gpuCount: 1 }, env: {} }), null);
  assert.equal(cudaDevicePin({ hardware: { status: 'supported', gpu, gpuCount: 2 }, env: { CUDA_VISIBLE_DEVICES: '1' } }), null);
  assert.equal(cudaDevicePin({ hardware: { status: 'supported', gpu, gpuCount: 2 }, env: { cuda_visible_devices: '' } }), null);
  assert.equal(cudaDevicePin({ hardware: { status: 'supported', gpu: { ...gpu, uuid: null }, gpuCount: 2 }, env: {} }), null);
  assert.equal(cudaDevicePin({ hardware: { status: 'supported', gpu: null, gpuCount: 2 }, env: {} }), null);
});

test('with several GPUs the highest compute capability decides', () => {
  const selection = selectCudaTarget({
    gpus: [
      { name: 'Quadro P2000', driverVersion: '575.51.03', computeCapability: '6.1' },
      { name: 'NVIDIA RTX PRO 6000', driverVersion: '575.51.03', computeCapability: '12.0' }
    ],
    manifest,
    platform: 'linux',
    arch: 'x64'
  });
  assert.equal(selection.gpu.name, 'NVIDIA RTX PRO 6000');
  assert.equal(selection.target.id, 'cuda-cu128');
  assert.equal(selection.gpuCount, 2);
  assert.match(selection.warnings.join(' '), /2 NVIDIA GPUs/);
});

test('no nvidia-smi anywhere means no NVIDIA GPU: unsupported_hardware before any download', async () => {
  const { result, calls } = await detect({ platform: 'win32', script: () => ({ enoent: true }) });
  assert.equal(result.status, 'unsupported');
  assert.equal(result.code, 'unsupported_hardware');
  assert.equal(result.reason, 'no_nvidia_gpu');
  assert.equal(calls.length, nvidiaSmiCandidates({ platform: 'win32', env: {} }).length);
});

test('nvidia-smi in the NVSMI folder is used when System32 has none', async () => {
  const { result, calls } = await detect({
    platform: 'win32',
    script: (command) => (command.includes('System32') ? { enoent: true } : { stdout: 'NVIDIA GeForce RTX 4070, 566.36, 8.9\n' })
  });
  assert.equal(result.status, 'supported');
  assert.equal(calls[0].command, 'C:\\Windows\\System32\\nvidia-smi.exe');
  assert.equal(calls[1].command, 'C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe');
  assert.equal(calls[1].cwd, 'C:\\Program Files\\NVIDIA Corporation\\NVSMI', 'spawned in its own folder, not the app\'s cwd');
});

test('a hanging nvidia-smi resolves as unknown after the timeout instead of blocking', async () => {
  const started = Date.now();
  const { result } = await detect({ script: () => ({ hang: true }), timeoutMs: 150 });
  assert.equal(result.status, 'unknown');
  assert.match(result.message, /did not answer/);
  assert.ok(Date.now() - started < 2000);
});

test('a failing nvidia-smi (driver not loaded) is unknown, not "no GPU"', async () => {
  const { result } = await detect({
    script: () => ({ stdout: '', stderr: "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.", code: 9 })
  });
  assert.equal(result.status, 'unknown');
  assert.match(result.message, /couldn't communicate with the NVIDIA driver/);
});

test('Apple Silicon never runs nvidia-smi', async () => {
  let queried = false;
  const result = await detectHardwareTarget({
    platform: 'darwin',
    arch: 'arm64',
    osRelease: '24.1.0',
    manifest,
    queryGpus: async () => { queried = true; return { status: 'ok', gpus: [] }; }
  });
  assert.equal(queried, false);
  assert.equal(result.target.id, 'mlx');
  const old = await detectHardwareTarget({ platform: 'darwin', arch: 'arm64', osRelease: '22.1.0', manifest });
  assert.equal(old.code, 'unsupported_hardware');
});

test('runWithTimeout reports spawn failures without throwing', async () => {
  const result = await runWithTimeout('x', [], {
    spawnFn: () => { const error = new Error('EACCES'); error.code = 'EACCES'; throw error; },
    timeoutMs: 100
  });
  assert.equal(result.status, 'failed');
});

test('nvidiaSmiCandidates honours SystemRoot and ProgramW6432 on Windows', () => {
  assert.deepEqual(nvidiaSmiCandidates({ platform: 'win32', env: { SystemRoot: 'D:\\WINDOWS', ProgramW6432: 'D:\\Program Files' } }), [
    'D:\\WINDOWS\\System32\\nvidia-smi.exe',
    'D:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe'
  ]);
});

// A bare name would make Windows search the current directory first, where a
// planted nvidia-smi.exe could run; PATH is resolved here, absolute folders only.
test('nvidiaSmiCandidates: driver folders first, then absolute PATH folders, never a bare or relative name', () => {
  const win = nvidiaSmiCandidates({
    platform: 'win32',
    env: { Path: 'C:\\Windows\\system32;;.;relative\\dir;"D:\\Tools\\NV";\\drive-relative;C:rel;\\\\server\\share\\bin' }
  });
  assert.deepEqual(win, [
    'C:\\Windows\\System32\\nvidia-smi.exe',
    'C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe',
    'D:\\Tools\\NV\\nvidia-smi.exe',
    '\\\\server\\share\\bin\\nvidia-smi.exe'
  ]);
  const linux = nvidiaSmiCandidates({ platform: 'linux', env: { PATH: '/usr/bin:.::bin:/opt/nvidia/bin:/usr/local/bin' } });
  assert.deepEqual(linux, ['/usr/bin/nvidia-smi', '/usr/local/bin/nvidia-smi', '/opt/nvidia/bin/nvidia-smi']);
  for (const candidate of [...win, ...linux]) {
    assert.ok(path.win32.isAbsolute(candidate) || path.posix.isAbsolute(candidate), candidate);
  }
});

test('archListSupports: same-major cubins and PTX forward compatibility', () => {
  const cu124 = ['sm_50', 'sm_60', 'sm_70', 'sm_75', 'sm_80', 'sm_86', 'sm_90'];
  assert.equal(archListSupports(cu124, '8.9'), true); // sm_86 cubin runs on 8.9
  assert.equal(archListSupports(cu124, '6.1'), true);
  assert.equal(archListSupports(cu124, '12.0'), false);
  assert.equal(archListSupports(cu124, '3.7'), false);
  assert.equal(archListSupports(['sm_75', 'sm_120', 'compute_120'], '12.1'), true);
  assert.equal(archListSupports(['sm_75', 'sm_80', 'compute_90'], '10.0'), true); // PTX JIT
  assert.equal(archListSupports([], '8.6'), false);
});
