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
