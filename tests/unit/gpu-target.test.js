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
  const spawnFn = (command, args) => {
    calls.push({ command, args });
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
    { name: 'NVIDIA GeForce RTX 4090', driverVersion: '560.35.03', computeCapability: '8.9' },
    { name: 'Tesla T4', driverVersion: '535.104.05', computeCapability: '7.5' }
  ]);
  assert.deepEqual(parseNvidiaSmiCsv('GeForce GTX 1080, 470.82\r\n', { withComputeCap: false }), [
    { name: 'GeForce GTX 1080', driverVersion: '470.82', computeCapability: null }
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

test('pre-Turing GPUs stay on cu124: Maxwell 5.2, Pascal 6.1, Volta 7.0', async () => {
  for (const cc of ['5.0', '5.2', '6.1', '7.0']) {
    const { result } = await detect({ script: () => ({ stdout: `GPU, 550.120, ${cc}\n` }) });
    assert.equal(result.target.id, 'cuda-cu124', cc);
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

test('a recent driver that cannot report compute capability defaults to cu124 with a warning', () => {
  const selection = selectCudaTarget({
    gpus: [{ name: 'Some GPU', driverVersion: '550.54.14', computeCapability: null }],
    manifest,
    platform: 'linux',
    arch: 'x64'
  });
  assert.equal(selection.target.id, 'cuda-cu124');
  assert.match(selection.warnings[0], /could not be read/);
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
  assert.match(selection.warnings.join(' '), /2 NVIDIA GPUs/);
});

test('no nvidia-smi anywhere means no NVIDIA GPU: unsupported_hardware before any download', async () => {
  const { result, calls } = await detect({ platform: 'win32', script: () => ({ enoent: true }) });
  assert.equal(result.status, 'unsupported');
  assert.equal(result.code, 'unsupported_hardware');
  assert.equal(result.reason, 'no_nvidia_gpu');
  assert.equal(calls.length, nvidiaSmiCandidates({ platform: 'win32', env: {} }).length);
});

test('nvidia-smi on a fallback path is used when it is not on PATH', async () => {
  const { result, calls } = await detect({
    platform: 'win32',
    script: (command) => (command === 'nvidia-smi' ? { enoent: true } : { stdout: 'NVIDIA GeForce RTX 4070, 566.36, 8.9\n' })
  });
  assert.equal(result.status, 'supported');
  assert.equal(calls[1].command, 'C:\\Windows\\System32\\nvidia-smi.exe');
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
    'nvidia-smi',
    'D:\\WINDOWS\\System32\\nvidia-smi.exe',
    'D:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe'
  ]);
  assert.deepEqual(nvidiaSmiCandidates({ platform: 'linux', env: {} })[0], 'nvidia-smi');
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
