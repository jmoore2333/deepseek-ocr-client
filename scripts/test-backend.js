#!/usr/bin/env node
/* eslint-disable no-console */
// npm run test:backend: the Python backend tests, as CI's backend job runs them:
//   <python> -W error::ResourceWarning -m unittest discover -s tests/backend
//   <python> scripts/test-backend-helpers.py
//
// Interpreter: $DEEPSEEK_OCR_TEST_PYTHON if set, else ./venv (the development
// environment start.py creates) if it exists, else python3 (python on Windows).
// It needs the packages .github/scripts/install-python-test-deps.sh installs; with
// torch the model-loader tests run too, without it they are skipped. The tests
// isolate the backend's data, cache and discovery file themselves
// (tests/backend/isolated_backend.py). No bytecode is written into the tree.
const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');

const projectRoot = path.resolve(__dirname, '..');

const STEPS = [
  { name: 'tests/backend', args: ['-W', 'error::ResourceWarning', '-m', 'unittest', 'discover', '-s', 'tests/backend'] },
  { name: 'scripts/test-backend-helpers.py', args: ['scripts/test-backend-helpers.py'] }
];

function pickPython({ env = process.env, platform = process.platform, root = projectRoot, exists = fs.existsSync } = {}) {
  if (env.DEEPSEEK_OCR_TEST_PYTHON) {
    return env.DEEPSEEK_OCR_TEST_PYTHON;
  }
  const venvPython = platform === 'win32' ? path.join(root, 'venv', 'Scripts', 'python.exe') : path.join(root, 'venv', 'bin', 'python');
  if (exists(venvPython)) {
    return venvPython;
  }
  return platform === 'win32' ? 'python' : 'python3';
}

function main() {
  const python = pickPython();
  const env = { ...process.env, PYTHONDONTWRITEBYTECODE: '1' };
  console.log(`[test-backend] Python: ${python}`);
  const failed = [];
  for (const step of STEPS) {
    console.log(`[test-backend] ${step.name}`);
    const result = spawnSync(python, step.args, { cwd: projectRoot, env, stdio: 'inherit' });
    if (result.error) {
      console.error(`[test-backend] could not run ${python}: ${result.error.message}. Set DEEPSEEK_OCR_TEST_PYTHON to a Python 3.11+ interpreter.`);
      return 1;
    }
    if (result.status !== 0) {
      failed.push(step.name);
    }
  }
  if (failed.length) {
    console.error(`[test-backend] FAIL: ${failed.join(', ')}`);
    return 1;
  }
  console.log('[test-backend] passed');
  return 0;
}

if (require.main === module) {
  process.exit(main());
}

module.exports = { STEPS, pickPython };
