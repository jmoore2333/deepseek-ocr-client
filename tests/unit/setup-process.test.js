'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');

const { createProcessRunner } = require('../../lib/setup-process');

const NODE = process.execPath;

test('run resolves with stdout and stderr tails and streams lines', async () => {
  const runner = createProcessRunner();
  const lines = [];
  const result = await runner.run(NODE, ['-e', 'console.log("one"); console.error("two"); process.stdout.write("three")'], {
    onLine: (line, stream) => lines.push(`${stream}:${line}`)
  });
  assert.equal(result.code, 0);
  assert.match(result.stdout, /one\nthree/);
  assert.match(result.stderr, /two/);
  assert.deepEqual(lines.sort(), ['stderr:two', 'stdout:one', 'stdout:three']);
  assert.equal(runner.activeCount, 0);
});

test('a failing command rejects with both streams in error.output', async () => {
  const runner = createProcessRunner();
  await assert.rejects(
    runner.run(NODE, ['-e', 'console.log("hint on stdout"); console.error("boom"); process.exit(3)'], { label: 'tool' }),
    (error) => {
      assert.equal(error.code, 'setup_command_failed');
      assert.equal(error.exitCode, 3);
      assert.match(error.message, /tool failed \(exit code 3\)/);
      assert.match(error.output, /hint on stdout/);
      assert.match(error.output, /boom/);
      return true;
    }
  );
});

test('a missing command rejects instead of throwing', async () => {
  const runner = createProcessRunner();
  await assert.rejects(runner.run('/definitely/not/here/uv', []), /could not be started/);
});

test('a command that runs too long is killed and rejects with setup_timeout', async () => {
  const runner = createProcessRunner();
  const started = Date.now();
  await assert.rejects(
    runner.run(NODE, ['-e', 'setInterval(() => {}, 1000)'], { timeoutMs: 300 }),
    (error) => error.code === 'setup_timeout'
  );
  assert.ok(Date.now() - started < 5000);
  assert.equal(runner.activeCount, 0);
});

test('cancel stops running children and refuses new ones', async () => {
  const runner = createProcessRunner();
  const pending = runner.run(NODE, ['-e', 'console.log("started"); setInterval(() => {}, 1000)'], {
    onLine: () => {
      assert.equal(runner.cancel(), 1);
    }
  });
  await assert.rejects(pending, (error) => error.code === 'setup_cancelled');
  assert.equal(runner.cancelled, true);
  await assert.rejects(runner.run(NODE, ['-e', '']), (error) => error.code === 'setup_cancelled');
  assert.throws(() => runner.throwIfCancelled(), (error) => error.code === 'setup_cancelled');
});

test('run reports each child to onSpawn and onExit', async () => {
  const runner = createProcessRunner();
  const events = [];
  await runner.run(NODE, ['-e', ''], {
    onSpawn: (info) => events.push(['spawn', info.pid, info.command]),
    onExit: (info) => events.push(['exit', info.pid, info.command])
  });
  assert.equal(events.length, 2);
  assert.equal(events[0][0], 'spawn');
  assert.equal(events[1][0], 'exit');
  assert.equal(events[0][1], events[1][1]);
  assert.ok(Number.isInteger(events[0][1]) && events[0][1] > 0);
  assert.equal(events[0][2], NODE);
  // A throwing hook does not break the run.
  const result = await runner.run(NODE, ['-e', 'process.stdout.write("ok")'], { onSpawn: () => { throw new Error('hook'); } });
  assert.equal(result.stdout, 'ok');
});
