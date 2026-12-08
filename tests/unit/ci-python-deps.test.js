// CI's backend and MCP jobs install their Python packages with
// .github/scripts/install-python-test-deps.sh: the hash lock
// requirements/locks/base-universal.txt when it exists, else a fallback list, then
// `pip check`. These tests run the script with a fake `python` that records its calls,
// and check that the workflow uses it instead of a hand-kept list.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawnSync } = require('child_process');

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INSTALL_SCRIPT = path.join(REPO_ROOT, '.github', 'scripts', 'install-python-test-deps.sh');
const CI_WORKFLOW = path.join(REPO_ROOT, '.github', 'workflows', 'ci.yml');
const LOCK = 'requirements/locks/base-universal.txt';
const NO_BASH = process.platform === 'win32' ? 'needs bash and a POSIX fake python' : false;

const FAKE_PYTHON = `#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$FAKE_PYTHON_LOG"
if [[ "$*" == "-m pip check" && -n "\${FAKE_PIP_CHECK_FAILS:-}" ]]; then
  echo "somepackage 1.0 requires missing, which is not installed." >&2
  exit 1
fi
exit 0
`;

function runInstall({ withLock, pipCheckFails = false }) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'ci-python-deps-'));
  try {
    const bin = path.join(root, 'bin');
    const project = path.join(root, 'project');
    fs.mkdirSync(bin);
    fs.mkdirSync(project);
    fs.writeFileSync(path.join(bin, 'python'), FAKE_PYTHON, { mode: 0o755 });
    if (withLock) {
      fs.mkdirSync(path.join(project, 'requirements', 'locks'), { recursive: true });
      fs.writeFileSync(path.join(project, LOCK), 'flask==3.1.3 \\\n    --hash=sha256:00\n');
    }
    const log = path.join(root, 'python-calls.log');
    const env = { ...process.env, PATH: `${bin}${path.delimiter}${process.env.PATH}`, FAKE_PYTHON_LOG: log };
    if (pipCheckFails) {
      env.FAKE_PIP_CHECK_FAILS = '1';
    }
    const result = spawnSync('bash', [INSTALL_SCRIPT], { cwd: project, env, encoding: 'utf8' });
    const calls = fs.existsSync(log) ? fs.readFileSync(log, 'utf8').trim().split('\n') : [];
    return { status: result.status, stdout: result.stdout, stderr: result.stderr, calls };
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
}

// The text of one job of ci.yml, from its "  <name>:" line to the next job.
function jobBlock(workflow, name) {
  const lines = workflow.split('\n');
  const start = lines.findIndex((line) => line === `  ${name}:`);
  assert.notEqual(start, -1, `ci.yml has no job "${name}"`);
  let end = start + 1;
  while (end < lines.length && !/^ {2}[A-Za-z0-9_-]+:\s*$/.test(lines[end]) && !/^\S/.test(lines[end])) {
    end += 1;
  }
  return lines.slice(start, end).join('\n');
}

test('with the lock, the install is exactly the hash-checked lock, then pip check', { skip: NO_BASH }, () => {
  const run = runInstall({ withLock: true });
  assert.equal(run.status, 0, run.stderr);
  assert.deepEqual(run.calls, [
    '-m pip install --upgrade pip',
    `-m pip install --require-hashes --no-deps -r ${LOCK}`,
    '-m pip check'
  ]);
});

test('without the lock, the fallback covers the model store and the MCP server, then pip check', { skip: NO_BASH }, () => {
  const run = runInstall({ withLock: false });
  assert.equal(run.status, 0, run.stderr);
  assert.equal(run.calls.length, 3, run.calls.join('\n'));
  assert.equal(run.calls[0], '-m pip install --upgrade pip');
  const install = run.calls[1];
  assert.match(install, /^-m pip install /);
  assert.doesNotMatch(install, /--require-hashes/);
  for (const name of ['flask', 'pillow', 'numpy', 'pypdfium2', 'pypdf', 'huggingface-hub', 'requests', 'mcp[cli]', 'httpx']) {
    assert.ok(install.split(' ').some((arg) => arg.toLowerCase().startsWith(name)), `the fallback list must install ${name}: ${install}`);
  }
  assert.equal(run.calls[2], '-m pip check');
  assert.match(run.stdout, /does not exist yet; installing the fallback list/);
});

test('a failing pip check fails the step', { skip: NO_BASH }, () => {
  const run = runInstall({ withLock: true, pipCheckFails: true });
  assert.notEqual(run.status, 0);
  assert.equal(run.calls.at(-1), '-m pip check');
});

test('the backend and MCP jobs install through the script, and the MCP job has Node for its smoke test', () => {
  const workflow = fs.readFileSync(CI_WORKFLOW, 'utf8');
  for (const job of ['backend', 'mcp']) {
    const block = jobBlock(workflow, job);
    assert.match(block, /run: bash \.github\/scripts\/install-python-test-deps\.sh/, `job ${job}`);
    assert.doesNotMatch(block, /pip install "(flask|mcp)/, `job ${job} must not keep its own package list`);
  }
  const mcp = jobBlock(workflow, 'mcp');
  const node = mcp.indexOf('actions/setup-node@');
  const smoke = mcp.indexOf('scripts/test-mcp-smoke.py');
  assert.ok(node !== -1 && smoke !== -1 && node < smoke, 'the mcp job must set up Node before the MCP smoke test');
});

test(
  'once the runtime pins exist, CI has its lock (no silent fallback)',
  { skip: fs.existsSync(path.join(REPO_ROOT, 'requirements', 'runtime.json')) ? false : 'requirements/runtime.json does not exist on this branch' },
  () => {
    assert.ok(fs.existsSync(path.join(REPO_ROOT, LOCK)), `${LOCK} is missing: CI would install the fallback list instead of the lock`);
  }
);

// --- pip-audit of the locks (.github/scripts/audit-python-locks.sh) ---

const AUDIT_SCRIPT = path.join(REPO_ROOT, '.github', 'scripts', 'audit-python-locks.sh');

// Records each audited requirements file; exits with $FAKE_AUDIT_STATUS.
const FAKE_AUDIT_PYTHON = `#!/usr/bin/env bash
args=("$@")
for ((i = 0; i < \${#args[@]}; i++)); do
  if [[ "\${args[$i]}" == "-r" ]]; then
    printf '=== %s\\n' "$*" >> "$FAKE_PYTHON_LOG"
    cat "\${args[$((i + 1))]}" >> "$FAKE_PYTHON_LOG"
  fi
done
exit "\${FAKE_AUDIT_STATUS:-0}"
`;

const LOCK_WITH_PINNED_TRANSFORMERS = [
  '# This file was autogenerated by uv via the following command:',
  'pillow==12.3.0 \\',
  '    --hash=sha256:aa',
  '    # via -r requirements/base.in',
  'transformers==4.46.3 \\',
  '    --hash=sha256:bb \\',
  '    --hash=sha256:cc',
  '    # via -r requirements/base.in',
  'urllib3==2.8.0 ; sys_platform != "emscripten" \\',
  '    --hash=sha256:dd',
  ''
].join('\n');

function runAudit({ locks, auditStatus = 0 }) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'ci-pip-audit-'));
  try {
    const bin = path.join(root, 'bin');
    const project = path.join(root, 'project');
    fs.mkdirSync(bin);
    fs.mkdirSync(project);
    fs.writeFileSync(path.join(bin, 'python'), FAKE_AUDIT_PYTHON, { mode: 0o755 });
    for (const [name, text] of Object.entries(locks)) {
      fs.mkdirSync(path.join(project, 'requirements', 'locks'), { recursive: true });
      fs.writeFileSync(path.join(project, 'requirements', 'locks', name), text);
    }
    const log = path.join(root, 'audited.log');
    const env = { ...process.env, PATH: `${bin}${path.delimiter}${process.env.PATH}`, FAKE_PYTHON_LOG: log, FAKE_AUDIT_STATUS: String(auditStatus) };
    const result = spawnSync('bash', [AUDIT_SCRIPT], { cwd: project, env, encoding: 'utf8' });
    return { status: result.status, stdout: result.stdout, stderr: result.stderr, audited: fs.existsSync(log) ? fs.readFileSync(log, 'utf8') : '' };
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
}

test('the lock audit reads every lock without installing, minus the deliberately pinned transformers', { skip: NO_BASH }, () => {
  const run = runAudit({ locks: { 'base-universal.txt': LOCK_WITH_PINNED_TRANSFORMERS, 'mlx-macos-arm64.txt': LOCK_WITH_PINNED_TRANSFORMERS } });
  assert.equal(run.status, 0, run.stderr);
  const calls = run.audited.split('\n').filter((line) => line.startsWith('=== '));
  assert.equal(calls.length, 2);
  for (const call of calls) {
    assert.match(call, /-m pip_audit --disable-pip --no-deps /);
  }
  assert.doesNotMatch(run.audited, /transformers|sha256:bb|sha256:cc/);
  assert.match(run.audited, /pillow==12\.3\.0 \\\n {4}--hash=sha256:aa/);
  assert.match(run.audited, /urllib3==2\.8\.0 ; sys_platform != "emscripten" \\\n {4}--hash=sha256:dd/);
  assert.match(run.stdout, /Not audited \(pinned on purpose, review by hand\): transformers/);
});

test('the lock audit fails when a lock pins a vulnerable version', { skip: NO_BASH }, () => {
  const run = runAudit({ locks: { 'base-universal.txt': LOCK_WITH_PINNED_TRANSFORMERS }, auditStatus: 1 });
  assert.equal(run.status, 1);
  assert.match(run.stdout, /::error title=pip-audit::requirements\/locks\/base-universal\.txt pins packages with known vulnerabilities/);
});

test('the lock audit passes when there are no locks yet', { skip: NO_BASH }, () => {
  const run = runAudit({ locks: {} });
  assert.equal(run.status, 0, run.stderr);
  assert.equal(run.audited, '');
});

test('the pip-audit job pins its tool and runs its steps only once locks exist', () => {
  const block = jobBlock(fs.readFileSync(CI_WORKFLOW, 'utf8'), 'pip-audit');
  assert.match(block, /pip install "pip-audit==\d+\.\d+\.\d+"/);
  assert.match(block, /run: bash \.github\/scripts\/audit-python-locks\.sh/);
  const steps = block.split(/\n(?= {6}- name: )/).slice(1);
  assert.ok(steps.length >= 4, block);
  for (const step of steps.filter((text) => !/- name: Checkout/.test(text))) {
    assert.match(step, /if: hashFiles\('requirements\/locks\/\*\.txt'\) != ''/, step.split('\n')[0].trim());
  }
});

// --- npm run test:backend (scripts/test-backend.js) ---

const { STEPS: BACKEND_STEPS, pickPython } = require('../../scripts/test-backend');

test('test:backend picks DEEPSEEK_OCR_TEST_PYTHON, then ./venv, then the platform default', () => {
  const root = path.join(path.sep, 'repo');
  const none = () => false;
  assert.equal(pickPython({ env: { DEEPSEEK_OCR_TEST_PYTHON: '/x/python' }, platform: 'darwin', root, exists: () => true }), '/x/python');
  const posixVenv = path.join(root, 'venv', 'bin', 'python');
  const windowsVenv = path.join(root, 'venv', 'Scripts', 'python.exe');
  assert.equal(pickPython({ env: {}, platform: 'linux', root, exists: (p) => p === posixVenv }), posixVenv);
  assert.equal(pickPython({ env: {}, platform: 'win32', root, exists: (p) => p === windowsVenv }), windowsVenv);
  assert.equal(pickPython({ env: {}, platform: 'darwin', root, exists: none }), 'python3');
  assert.equal(pickPython({ env: {}, platform: 'win32', root, exists: none }), 'python');
});

test('test:backend runs the same commands as the CI backend job', () => {
  const backend = jobBlock(fs.readFileSync(CI_WORKFLOW, 'utf8'), 'backend');
  for (const step of BACKEND_STEPS) {
    assert.ok(backend.includes(`run: python ${step.args.join(' ')}`), `ci.yml's backend job must run: python ${step.args.join(' ')}`);
  }
});
