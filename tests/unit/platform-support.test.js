'use strict';

const assert = require('node:assert/strict');
const path = require('node:path');
const test = require('node:test');

const {
  UNSUPPORTED_HARDWARE,
  checkWindowsVcRuntime,
  describeMissingVcRuntime,
  describeSupportedSystems,
  evaluatePlatformSupport,
  macosVersionForDarwin
} = require('../../lib/platform-support');
const { loadRuntimeManifest } = require('../../lib/runtime-manifest');

const manifest = loadRuntimeManifest(path.resolve(__dirname, '..', '..', 'requirements'));

function decide(platform, arch, osRelease, runningUnderTranslation = false) {
  return evaluatePlatformSupport({ platform, arch, osRelease, runningUnderTranslation, manifest });
}

test('D7: every OS / architecture / macOS version combination', () => {
  const cases = [
    // [platform, arch, os.release(), translated, expected]
    ['darwin', 'arm64', '23.0.0', false, 'mlx'], // macOS 14.0 Sonoma
    ['darwin', 'arm64', '24.6.0', false, 'mlx'], // macOS 15
    ['darwin', 'arm64', '25.1.0', false, 'mlx'], // macOS 26 Tahoe
    ['darwin', 'arm64', '27.2.0', false, 'mlx'],
    ['darwin', 'arm64', '22.6.0', false, 'macos_too_old'], // macOS 13 Ventura (F96)
    ['darwin', 'arm64', '21.6.0', false, 'macos_too_old'], // macOS 12
    ['darwin', 'arm64', '20.1.0', false, 'macos_too_old'], // macOS 11
    ['darwin', 'arm64', '', false, 'macos_too_old'],
    ['darwin', 'x64', '23.4.0', false, 'intel_mac'],
    ['darwin', 'x64', '19.6.0', false, 'intel_mac'],
    ['darwin', 'x64', '24.1.0', true, 'rosetta'], // x64 build on Apple Silicon
    ['win32', 'x64', '10.0.22631', false, 'torch'],
    ['win32', 'arm64', '10.0.26100', false, 'unsupported_arch'],
    ['win32', 'x64', '10.0.26100', true, 'unsupported_arch'], // x64 emulation on Windows on ARM
    ['win32', 'ia32', '10.0.19045', false, 'unsupported_arch'],
    ['linux', 'x64', '6.8.0-49-generic', false, 'torch'],
    ['linux', 'arm64', '6.8.0', false, 'unsupported_arch'],
    ['freebsd', 'x64', '14.1-RELEASE', false, 'unsupported_platform'],
    ['aix', 'ppc64', '7.2', false, 'unsupported_platform']
  ];
  for (const [platform, arch, osRelease, translated, expected] of cases) {
    const result = decide(platform, arch, osRelease, translated);
    const label = `${platform}/${arch}/${osRelease}${translated ? '/translated' : ''}`;
    if (expected === 'mlx' || expected === 'torch') {
      assert.equal(result.supported, true, label);
      assert.equal(result.runtimeBackend, expected, label);
    } else {
      assert.equal(result.supported, false, label);
      assert.equal(result.code, UNSUPPORTED_HARDWARE, label);
      assert.equal(result.reason, expected, label);
      assert.match(result.message, /Apple Silicon Macs \(M1 or newer\) running macOS 14/, `${label}: states what is supported`);
    }
  }
});

test('refusal messages name the problem before the support statement', () => {
  assert.match(decide('darwin', 'arm64', '22.6.0').message, /^This Mac runs macOS 13, but the Apple Silicon runtime \(MLX\) needs macOS 14/);
  assert.match(decide('darwin', 'x64', '23.0.0').message, /^This Mac has an Intel processor\./);
  assert.match(decide('darwin', 'x64', '23.0.0', true).message, /Rosetta/);
  assert.match(decide('win32', 'arm64', '10.0').message, /^Windows on arm64 is not supported/);
});

test('the support statement is generated from the manifest thresholds', () => {
  const text = describeSupportedSystems(manifest);
  assert.match(text, /compute capability 6\.0 or higher \(GeForce GTX 10 series or newer\)/);
  assert.match(text, /527\.41 or newer on Windows and 525\.60\.13 or newer on Linux/);
  assert.match(text, /Blackwell GPUs need driver 570 or newer/);
  assert.match(text, /Intel Macs/);
});

test('macosVersionForDarwin maps kernel releases to macOS versions', () => {
  assert.equal(macosVersionForDarwin('19.6.0'), '10.15');
  assert.equal(macosVersionForDarwin('20.6.0'), '11');
  assert.equal(macosVersionForDarwin('22.6.0'), '13');
  assert.equal(macosVersionForDarwin('23.6.0'), '14');
  assert.equal(macosVersionForDarwin('24.0.0'), '15');
  assert.equal(macosVersionForDarwin('25.0.0'), '26');
  assert.equal(macosVersionForDarwin('nonsense'), null);
});

test('checkWindowsVcRuntime looks for the redistributable DLLs in System32', () => {
  const present = new Set(['D:\\Win\\System32\\vcruntime140.dll']);
  const missing = checkWindowsVcRuntime({ systemRoot: 'D:\\Win', existsSync: (p) => present.has(p) });
  assert.deepEqual(missing, { ok: false, missing: ['msvcp140.dll'] });
  present.add('D:\\Win\\System32\\msvcp140.dll');
  assert.deepEqual(checkWindowsVcRuntime({ systemRoot: 'D:\\Win', existsSync: (p) => present.has(p) }), { ok: true, missing: [] });
  assert.equal(checkWindowsVcRuntime({ systemRoot: undefined, existsSync: (p) => p === 'C:\\Windows\\System32\\msvcp140.dll' }).ok, true);
  const message = describeMissingVcRuntime(['msvcp140.dll']);
  assert.match(message, /Visual C\+\+ 2015-2022 Redistributable \(x64\)/);
  assert.match(message, /https:\/\/aka\.ms\/vs\/17\/release\/vc_redist\.x64\.exe/);
});
