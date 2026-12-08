'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');

const {
  compareDottedVersions,
  findTarget,
  getLockPath,
  listTargets,
  loadRuntimeManifest,
  parseLockPins,
  validateLockText,
  validateManifest
} = require('../../lib/runtime-manifest');

const ROOT = path.resolve(__dirname, '..', '..');
const REQUIREMENTS_DIR = path.join(ROOT, 'requirements');
const manifest = loadRuntimeManifest(REQUIREMENTS_DIR);

test('the manifest names exact Python and uv versions and a target for every supported platform', () => {
  assert.match(manifest.python_version, /^3\.11\.\d+$/);
  assert.match(manifest.uv_version, /^\d+\.\d+\.\d+$/);
  assert.deepEqual(listTargets(manifest, { platform: 'darwin', arch: 'arm64' }).map((t) => t.id), ['mlx']);
  for (const platform of ['win32', 'linux']) {
    assert.deepEqual(
      listTargets(manifest, { platform, arch: 'x64' }).map((t) => t.id).sort(),
      ['cuda-cu124', 'cuda-cu128']
    );
  }
  assert.deepEqual(listTargets(manifest, { platform: 'darwin', arch: 'x64' }), []);
  assert.deepEqual(listTargets(manifest, { platform: 'win32', arch: 'arm64' }), []);
  assert.equal(findTarget(manifest, { id: 'mlx', platform: 'darwin', arch: 'arm64' }).lock, 'locks/mlx-macos-arm64.txt');
  assert.equal(findTarget(manifest, { id: 'mlx', platform: 'linux', arch: 'x64' }), null);
});

test('CUDA compute capability ranges are contiguous and cu128 only serves Blackwell', () => {
  for (const platform of ['win32', 'linux']) {
    const [cu124, cu128] = ['cuda-cu124', 'cuda-cu128'].map((id) => findTarget(manifest, { id, platform, arch: 'x64' }));
    assert.equal(cu124.min_compute_capability, '6.0');
    assert.equal(cu124.max_compute_capability, cu128.min_compute_capability);
    assert.equal(cu128.min_compute_capability, '10.0');
    assert.ok(compareDottedVersions(cu128.min_driver_version, '570') >= 0);
  }
});

test('every committed lock exists, is hashed and keeps the runtime invariants', () => {
  const locks = [
    ...manifest.targets.map((target) => ({ target, lock: target.lock })),
    ...manifest.extra_locks.map((extra) => ({ target: null, lock: extra.lock }))
  ];
  for (const { target, lock } of locks) {
    const lockPath = target ? getLockPath(REQUIREMENTS_DIR, target) : path.join(REQUIREMENTS_DIR, lock);
    const text = fs.readFileSync(lockPath, 'utf-8');
    assert.deepEqual(validateLockText({ manifest, target, text }), [], lock);
    assert.match(text, /node scripts\/compile-python-locks\.js/, `${lock} names its compile command`);
  }
});

test('the MLX lock pins mlx-vlm 0.5.0 with transformers 4.46.3 and has no torch', () => {
  const target = findTarget(manifest, { id: 'mlx', platform: 'darwin', arch: 'arm64' });
  const pins = parseLockPins(fs.readFileSync(getLockPath(REQUIREMENTS_DIR, target), 'utf-8'));
  assert.equal(pins.get('mlx-vlm'), '0.5.0');
  assert.equal(pins.get('transformers'), '4.46.3');
  assert.equal(pins.has('torch'), false);
  assert.ok(compareDottedVersions(pins.get('certifi'), '2026.10.19') >= 0);
});

test('download-uv.sh and download-uv.ps1 pin the uv version of the manifest', () => {
  const shell = fs.readFileSync(path.join(ROOT, 'scripts', 'download-uv.sh'), 'utf-8');
  const powershell = fs.readFileSync(path.join(ROOT, 'scripts', 'download-uv.ps1'), 'utf-8');
  assert.equal(/^UV_VERSION="([^"]+)"/m.exec(shell)[1], manifest.uv_version);
  assert.equal(/^\$UvVersion = "([^"]+)"/m.exec(powershell)[1], manifest.uv_version);
  for (const text of [shell, powershell]) {
    const digests = text.match(/"[0-9a-f]{64}"/g) || [];
    assert.ok(digests.length >= 2, 'archive and binary digests are pinned');
    assert.doesNotMatch(text, /command -v uv|Get-Command uv/, 'never falls back to a uv on PATH');
  }
});

test('the packaged app ships the manifest and the runtime locks', () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf-8'));
  const entry = pkg.build.extraResources.find((resource) => resource.from === 'requirements');
  assert.ok(entry, 'requirements/ is an extraResource');
  assert.equal(entry.to, 'requirements');
  assert.ok(entry.filter.includes('runtime.json'));
  assert.ok(entry.filter.includes('locks/*.txt'));
  assert.ok(pkg.build.files.includes('lib/**/*'), 'the setup modules are packaged');
});

test('parseLockPins reads name==version lines and normalizes names', () => {
  const pins = parseLockPins([
    '# comment',
    'Huggingface_Hub==0.36.2 \\',
    '    --hash=sha256:aa',
    'numpy==2.4.6 ; python_full_version < \'3.12\' \\',
    'mcp[cli]==1.30.0 \\',
    '    # via -r mcp.in'
  ].join('\n'));
  assert.equal(pins.get('huggingface-hub'), '0.36.2');
  assert.equal(pins.get('numpy'), '2.4.6');
  assert.equal(pins.get('mcp'), '1.30.0');
});

test('validateLockText reports missing hashes, an old certifi and torch in the MLX lock', () => {
  const target = findTarget(manifest, { id: 'mlx', platform: 'darwin', arch: 'arm64' });
  const problems = validateLockText({
    manifest,
    target,
    text: [
      'certifi==2026.5.20 \\',
      '    --hash=sha256:aa',
      'transformers==4.46.3 \\',
      '    --hash=sha256:bb',
      'mlx-vlm==0.5.0',
      'torch==2.6.0 \\',
      '    --hash=sha256:cc'
    ].join('\n')
  });
  assert.ok(problems.some((problem) => problem.includes('mlx-vlm==0.5.0 has no --hash')), problems.join('; '));
  assert.ok(problems.some((problem) => problem.includes('certifi 2026.5.20 is older')));
  assert.ok(problems.some((problem) => problem.includes('torch must not be part of the MLX lock')));
});

test('validateLockText requires the CUDA build of torch for a CUDA target', () => {
  const target = findTarget(manifest, { id: 'cuda-cu128', platform: 'linux', arch: 'x64' });
  const problems = validateLockText({
    manifest,
    target,
    text: ['certifi==2026.11.20', 'transformers==4.46.3', 'torch==2.7.1+cu126', 'torchvision==0.22.1+cu128']
      .map((line) => `${line} \\\n    --hash=sha256:aa`).join('\n')
  });
  assert.deepEqual(problems, ['torch must be a +cu128 build, found 2.7.1+cu126']);
});

test('compareDottedVersions handles drivers, compute capabilities and local suffixes', () => {
  assert.equal(compareDottedVersions('525.60.13', '525.60.13'), 0);
  assert.equal(compareDottedVersions('525.60.2', '525.60.13'), -1);
  assert.equal(compareDottedVersions('570', '570.26'), -1);
  assert.equal(compareDottedVersions('12.0', '10.0'), 1);
  assert.equal(compareDottedVersions('2026.10.19', '2026.5.20'), 1);
  assert.equal(compareDottedVersions('2.6.0+cu124', '2.6.0'), 0);
});

test('validateManifest rejects malformed manifests', () => {
  const clone = () => JSON.parse(JSON.stringify(manifest));
  assert.throws(() => validateManifest({ ...clone(), schema: 99 }), /schema/);
  assert.throws(() => validateManifest({ ...clone(), python_version: '3.11' }), /python_version/);
  const escaping = clone();
  escaping.targets[0].lock = '../../etc/passwd';
  assert.throws(() => validateManifest(escaping), /relative path/);
  const duplicate = clone();
  duplicate.targets.push({ ...duplicate.targets[0] });
  assert.throws(() => validateManifest(duplicate), /duplicate target/);
  const missingDriver = clone();
  delete missingDriver.targets[1].min_driver_version;
  assert.throws(() => validateManifest(missingDriver), /min_driver_version/);
});

test('the MCP plugin resolves its dependencies with the same cutoff date as the locks', () => {
  // uv run --script reads this header; without a cutoff it would install whatever is newest.
  for (const script of ['backend/mcp_server.py', 'mcp-plugin/server/mcp_server.py']) {
    const header = fs.readFileSync(path.join(ROOT, script), 'utf8').split('# ///')[1] || '';
    const match = /^# exclude-newer = "([^"]+)"$/m.exec(header);
    assert.ok(match, `${script} has no exclude-newer in its script header`);
    assert.equal(match[1], manifest.exclude_newer, script);
  }
});
