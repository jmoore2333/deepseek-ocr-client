'use strict';

// Child processes of first-run setup (uv, the venv's Python), tracked so that
// Cancel and app quit can stop them: a uv download left running after the app
// quit would keep writing into the data root. Each run keeps the tail of
// stdout and stderr (torch's DLL hints go to stdout), can stream output lines,
// and can be bounded by a timeout.

const path = require('path');
const { spawn, spawnSync } = require('child_process');

const OUTPUT_TAIL_CHARS = 20000;
const KILL_ESCALATION_MS = 5000;

class SetupCancelledError extends Error {
  constructor(message = 'Setup was cancelled.') {
    super(message);
    this.name = 'SetupCancelledError';
    this.code = 'setup_cancelled';
  }
}

function createTail(max = OUTPUT_TAIL_CHARS) {
  let text = '';
  return {
    append(chunk) {
      text += chunk;
      if (text.length > max) {
        text = text.slice(text.length - max);
      }
    },
    toString() {
      return text;
    }
  };
}

function hasExited(child) {
  return child.exitCode !== null || child.signalCode !== null;
}

/**
 * Stop a child and its descendants. POSIX children run in their own process
 * group (spawned detached), so the whole group gets the signal; on Windows
 * taskkill /T ends the tree.
 */
function killProcessTree(child, { platform = process.platform, signal = 'SIGTERM', spawnSyncFn = spawnSync } = {}) {
  if (!child || !child.pid || hasExited(child)) {
    return;
  }
  if (platform === 'win32') {
    spawnSyncFn('taskkill', ['/pid', String(child.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore', timeout: 10000 });
    return;
  }
  try {
    process.kill(-child.pid, signal);
  } catch (error) {
    try {
      child.kill(signal);
    } catch (killError) {
      // Already gone.
    }
  }
}

// A tracking hook must never break the run it observes.
function notify(hook, info) {
  try {
    hook(info);
  } catch (error) {
    // Best effort only.
  }
}

function commandError(message, { code = 'setup_command_failed', result = null } = {}) {
  const error = new Error(message);
  error.code = code;
  if (result) {
    error.exitCode = result.code;
    error.output = result.output;
  }
  return error;
}

/**
 * A runner for setup's child processes.
 *   run(command, args, { env, cwd, timeoutMs, onLine, label, onSpawn, onExit })
 *     resolves { code, stdout, stderr, output } on exit code 0, rejects with
 *     error.code 'setup_command_failed' (error.output = combined tail),
 *     'setup_timeout' or 'setup_cancelled'. onSpawn({ pid, command }) and
 *     onExit({ pid, command }) let setup record its children in the setup
 *     lock (lib/python-env.js), so a later launch can stop children that
 *     outlived a crashed app.
 *   cancel() stops every running child; later run() calls reject at once.
 */
function createProcessRunner({ platform = process.platform, spawnFn = spawn } = {}) {
  const running = new Set();
  let cancelled = false;

  function run(command, args, {
    env = process.env,
    cwd,
    timeoutMs = 0,
    onLine = null,
    label = path.basename(command),
    onSpawn = null,
    onExit = null
  } = {}) {
    if (cancelled) {
      return Promise.reject(new SetupCancelledError());
    }
    return new Promise((resolve, reject) => {
      const stdout = createTail();
      const stderr = createTail();
      const output = createTail();
      const partial = { stdout: '', stderr: '' };
      let settled = false;
      let timedOut = false;
      let timer = null;
      let child;

      const emitLines = (stream, text, flush = false) => {
        const lines = (partial[stream] + text).split(/\r?\n|\r/);
        partial[stream] = flush ? '' : lines.pop();
        if (onLine) {
          for (const line of lines) {
            if (line.trim()) {
              onLine(line, stream);
            }
          }
        }
      };
      const finish = (callback) => {
        if (settled) {
          return;
        }
        settled = true;
        clearTimeout(timer);
        running.delete(child);
        if (onExit && child && child.pid) {
          notify(onExit, { pid: child.pid, command });
        }
        callback();
      };

      try {
        child = spawnFn(command, args, {
          env,
          cwd,
          windowsHide: true,
          stdio: ['ignore', 'pipe', 'pipe'],
          detached: platform !== 'win32'
        });
      } catch (error) {
        reject(commandError(`${label} could not be started: ${error.message}`));
        return;
      }
      running.add(child);
      if (onSpawn && child.pid) {
        notify(onSpawn, { pid: child.pid, command });
      }

      child.stdout.setEncoding('utf8');
      child.stderr.setEncoding('utf8');
      child.stdout.on('data', (text) => {
        stdout.append(text);
        output.append(text);
        emitLines('stdout', text);
      });
      child.stderr.on('data', (text) => {
        stderr.append(text);
        output.append(text);
        emitLines('stderr', text);
      });

      if (timeoutMs > 0) {
        timer = setTimeout(() => {
          timedOut = true;
          killProcessTree(child, { platform });
          setTimeout(() => killProcessTree(child, { platform, signal: 'SIGKILL' }), KILL_ESCALATION_MS).unref();
        }, timeoutMs);
      }

      child.on('error', (error) => {
        finish(() => reject(commandError(`${label} could not be started: ${error.message}`)));
      });
      child.on('close', (code, signal) => {
        emitLines('stdout', '', true);
        emitLines('stderr', '', true);
        const result = { code, signal, stdout: stdout.toString(), stderr: stderr.toString(), output: output.toString() };
        finish(() => {
          if (cancelled) {
            reject(new SetupCancelledError());
          } else if (timedOut) {
            reject(commandError(`${label} did not finish within ${Math.round(timeoutMs / 1000)} s`, { code: 'setup_timeout', result }));
          } else if (code !== 0) {
            reject(commandError(`${label} failed (${code === null ? `signal ${signal}` : `exit code ${code}`})`, { result }));
          } else {
            resolve(result);
          }
        });
      });
    });
  }

  function cancel() {
    cancelled = true;
    const children = [...running];
    for (const child of children) {
      killProcessTree(child, { platform });
    }
    if (children.length > 0) {
      setTimeout(() => {
        for (const child of children) {
          killProcessTree(child, { platform, signal: 'SIGKILL' });
        }
      }, KILL_ESCALATION_MS).unref();
    }
    return children.length;
  }

  function throwIfCancelled() {
    if (cancelled) {
      throw new SetupCancelledError();
    }
  }

  return {
    run,
    cancel,
    throwIfCancelled,
    get cancelled() {
      return cancelled;
    },
    get activeCount() {
      return running.size;
    }
  };
}

module.exports = {
  SetupCancelledError,
  createProcessRunner,
  killProcessTree
};
