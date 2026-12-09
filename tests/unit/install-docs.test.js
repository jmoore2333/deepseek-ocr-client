// docs/install.md states the hardware minimums first-run setup enforces (D7). The
// numbers live in requirements/runtime.json (the managed-runtime pins); this test
// fails when the two drift apart, naming the value the docs no longer state.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const MANIFEST_PATH = path.join(REPO_ROOT, 'requirements', 'runtime.json');
const INSTALL_DOC = path.join(REPO_ROOT, 'docs', 'install.md');

// Facts from the manifest that the install page must state verbatim.
function requiredInstallFacts(manifest) {
  const facts = [];
  for (const target of manifest.targets || []) {
    if (target.runtime_backend === 'torch') {
      facts.push({ value: target.min_compute_capability, why: `minimum compute capability of ${target.id} (${target.platform})` });
      facts.push({ value: target.min_driver_version, why: `minimum NVIDIA driver of ${target.id} (${target.platform})` });
    } else if (target.platform === 'darwin' && target.macosx_deployment_target) {
      const major = String(target.macosx_deployment_target).split('.')[0];
      facts.push({ value: `macOS ${major}`, why: `minimum macOS of ${target.id}` });
    }
  }
  return facts;
}

function missingFacts(manifest, docText) {
  return requiredInstallFacts(manifest).filter((fact) => fact.value && !docText.includes(fact.value));
}

test('missingFacts names every manifest minimum the install page does not state', () => {
  const manifest = {
    targets: [
      { id: 'mlx', runtime_backend: 'mlx', platform: 'darwin', macosx_deployment_target: '14.0' },
      { id: 'cuda-a', runtime_backend: 'torch', platform: 'win32', min_compute_capability: '5.0', min_driver_version: '527.41' },
      { id: 'cuda-b', runtime_backend: 'torch', platform: 'linux', min_compute_capability: '10.0', min_driver_version: '570.26' }
    ]
  };
  const doc = 'macOS 14 or newer; compute capability 5.0 or higher; driver 527.41 or newer.';
  assert.deepEqual(missingFacts(manifest, doc).map((fact) => fact.value), ['10.0', '570.26']);
});

test(
  'docs/install.md states the GPU, driver and macOS minimums of requirements/runtime.json',
  { skip: fs.existsSync(MANIFEST_PATH) ? false : 'requirements/runtime.json does not exist on this branch' },
  () => {
    const manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));
    const missing = missingFacts(manifest, fs.readFileSync(INSTALL_DOC, 'utf8'));
    assert.deepEqual(
      missing.map((fact) => `${fact.value} (${fact.why})`),
      [],
      'Update the "Supported systems" section of docs/install.md to match requirements/runtime.json'
    );
  }
);
