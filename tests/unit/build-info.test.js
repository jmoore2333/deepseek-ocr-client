'use strict';

const assert = require('node:assert/strict');
const { spawnSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');

const {
  BUILD_INFO_FILE,
  createBuildInfo,
  formatBuildLabel,
  parseBuildInfo,
  readGitSource,
  resolveBuildInfo,
  runGit
} = require('../../lib/build-info');

const SHA = '0123456789abcdef0123456789abcdef01234567';
const OTHER_SHA = 'fedcba9876543210fedcba9876543210fedcba98';
const RESOURCES = path.join(path.sep, 'app', 'Resources');

function tempDir(t) {
  const dir = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'build-info-test-')));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  return dir;
}

// A readFile stub serving one build-info.json from RESOURCES.
function serving(text) {
  return (filePath) => {
    if (filePath !== path.join(RESOURCES, BUILD_INFO_FILE) || text === null) {
      const error = new Error(`ENOENT: ${filePath}`);
      error.code = 'ENOENT';
      throw error;
    }
    return text;
  };
}

// A git stub: answers per subcommand, records the calls.
function fakeGit({ topLevel, head = SHA, status = '' }) {
  const calls = [];
  const git = async (args, cwd) => {
    calls.push({ args, cwd });
    if (args[0] === 'rev-parse') return head === null ? null : `${topLevel}\n${head}\n`;
    if (args.includes('status')) return status;
    return null;
  };
  return { git, calls };
}

test('createBuildInfo writes a schema 1 record and drops what it cannot vouch for', () => {
  assert.deepEqual(createBuildInfo({ version: '2.1.0', gitCommit: SHA, gitDirty: false }),
    { schema: 1, version: '2.1.0', gitCommit: SHA, gitDirty: false });
  // electron-builder passes extraMetadata from the command line as strings or booleans.
  assert.equal(createBuildInfo({ version: '2.1.0', gitCommit: SHA, gitDirty: 'true' }).gitDirty, true);
  assert.equal(createBuildInfo({ version: '2.1.0', gitCommit: SHA, gitDirty: 'false' }).gitDirty, false);
  assert.equal(createBuildInfo({ version: '2.1.0', gitCommit: SHA, gitDirty: undefined }).gitDirty, null);
  assert.deepEqual(createBuildInfo({ version: '2.1.0', gitCommit: 'abc1234', gitDirty: true }),
    { schema: 1, version: '2.1.0', gitCommit: null, gitDirty: null });
  assert.equal(createBuildInfo({ version: '2.1.0', gitCommit: SHA.toUpperCase(), gitDirty: false }).gitCommit, null);
  const sha256 = 'a'.repeat(64);
  assert.equal(createBuildInfo({ version: '2.1.0', gitCommit: sha256, gitDirty: false }).gitCommit, sha256);
});

test('parseBuildInfo accepts only a valid record for this version', () => {
  const record = JSON.stringify(createBuildInfo({ version: '2.1.0', gitCommit: SHA, gitDirty: true }));
  assert.deepEqual(parseBuildInfo(record, '2.1.0'), { gitCommit: SHA, gitDirty: true });
  assert.equal(parseBuildInfo(record, '2.1.1'), null, 'a file left by another version describes another build');
  assert.equal(parseBuildInfo('{not json', '2.1.0'), null);
  assert.equal(parseBuildInfo('null', '2.1.0'), null);
  assert.equal(parseBuildInfo(JSON.stringify({ schema: 2, version: '2.1.0', gitCommit: SHA }), '2.1.0'), null);
  assert.deepEqual(parseBuildInfo(JSON.stringify({ schema: 1, version: '2.1.0', gitCommit: 'HEAD', gitDirty: false }), '2.1.0'),
    { gitCommit: null, gitDirty: null });
});

test('a packaged app reports the build-info.json written at build time', async () => {
  const text = `${JSON.stringify(createBuildInfo({ version: '2.1.0', gitCommit: SHA, gitDirty: false }))}\n`;
  const info = await resolveBuildInfo({
    isPackaged: true,
    version: '2.1.0',
    resourcesPath: RESOURCES,
    packageJson: { version: '2.1.0', gitCommit: OTHER_SHA, gitDirty: true },
    readFile: serving(text),
    git: async () => { throw new Error('a packaged app never runs git'); }
  });
  assert.deepEqual(info, { version: '2.1.0', gitCommit: SHA, gitDirty: false });
});

test('a packaged app without a usable build-info.json falls back to its package.json', async () => {
  const packageJson = { version: '2.1.0', gitCommit: OTHER_SHA, gitDirty: true };
  const base = { isPackaged: true, version: '2.1.0', resourcesPath: RESOURCES, packageJson };
  const expected = { version: '2.1.0', gitCommit: OTHER_SHA, gitDirty: true };
  assert.deepEqual(await resolveBuildInfo({ ...base, readFile: serving(null) }), expected);
  const stale = JSON.stringify(createBuildInfo({ version: '2.0.2', gitCommit: SHA, gitDirty: false }));
  assert.deepEqual(await resolveBuildInfo({ ...base, readFile: serving(stale) }), expected);
  assert.deepEqual(await resolveBuildInfo({ ...base, readFile: serving('garbage') }), expected);

  const bare = { ...base, packageJson: { version: '2.1.0' }, readFile: serving(null) };
  assert.deepEqual(await resolveBuildInfo(bare), { version: '2.1.0', gitCommit: null, gitDirty: null });
  assert.deepEqual(await resolveBuildInfo({ ...bare, resourcesPath: undefined, packageJson: null }),
    { version: '2.1.0', gitCommit: null, gitDirty: null });
});

// A fake checkout: appDir has a .git entry.
const HAS_GIT_DIR = () => true;

test('a development run reports HEAD and whether the checkout has changes', async () => {
  const appDir = path.resolve('/work/deepseek-ocr-client');
  const base = { appDir, platform: 'linux', exists: HAS_GIT_DIR };
  const clean = fakeGit({ topLevel: appDir });
  assert.deepEqual(await resolveBuildInfo({ ...base, isPackaged: false, version: '2.1.0', git: clean.git }),
    { version: '2.1.0', gitCommit: SHA, gitDirty: false });
  assert.deepEqual(clean.calls.map((call) => call.cwd), [appDir, appDir]);
  assert.deepEqual(clean.calls[1].args, ['--no-optional-locks', 'status', '--porcelain', '--untracked-files=normal']);

  const dirty = fakeGit({ topLevel: appDir, status: ' M main.js\n?? notes.txt\n' });
  assert.equal((await readGitSource({ ...base, git: dirty.git })).gitDirty, true);

  const statusFailed = fakeGit({ topLevel: appDir, status: null });
  assert.deepEqual(await readGitSource({ ...base, git: statusFailed.git }), { gitCommit: SHA, gitDirty: null });
});

test('a development run reports nulls without git or outside a checkout of the app', async () => {
  const appDir = path.resolve('/work/deepseek-ocr-client');
  const base = { appDir, platform: 'linux', exists: HAS_GIT_DIR };
  const unknown = { gitCommit: null, gitDirty: null };
  assert.deepEqual(await readGitSource({ ...base, git: async () => null }), unknown);
  // The app folder sits inside another repository (an extracted source ZIP).
  const parent = fakeGit({ topLevel: path.resolve('/work') });
  assert.deepEqual(await readGitSource({ ...base, git: parent.git }), unknown);
  assert.equal(parent.calls.length, 1, 'no status check for a foreign repository');
  assert.deepEqual(await readGitSource({ ...base, git: fakeGit({ topLevel: appDir, head: 'not-a-sha' }).git }), unknown);
  assert.deepEqual(await resolveBuildInfo({
    ...base,
    isPackaged: false,
    version: '2.1.0',
    git: async () => { throw new Error('boom'); }
  }), { version: '2.1.0', gitCommit: null, gitDirty: null });

  // Without its own .git the folder is no checkout, and git is never started.
  const noCheckout = fakeGit({ topLevel: appDir });
  const checked = [];
  const exists = (candidate) => { checked.push(candidate); return false; };
  assert.deepEqual(await readGitSource({ ...base, exists, git: noCheckout.git }), unknown);
  assert.deepEqual(checked, [path.join(appDir, '.git')]);
  assert.equal(noCheckout.calls.length, 0);
  assert.deepEqual(await readGitSource({ ...base, appDir: undefined, git: noCheckout.git }), unknown);
  assert.equal(noCheckout.calls.length, 0);
});

test('the checkout comparison ignores case only where the file system does', async () => {
  const appDir = path.resolve('/Work/App');
  const lower = fakeGit({ topLevel: path.resolve('/work/app') });
  const base = { appDir, exists: HAS_GIT_DIR, git: lower.git };
  assert.equal((await readGitSource({ ...base, platform: 'darwin' })).gitCommit, SHA);
  assert.equal((await readGitSource({ ...base, platform: 'win32' })).gitCommit, SHA);
  assert.equal((await readGitSource({ ...base, platform: 'linux' })).gitCommit, null);
});

test('formatBuildLabel gives the short commit for the About panel', () => {
  assert.equal(formatBuildLabel({ gitCommit: SHA, gitDirty: false }), '0123456');
  assert.equal(formatBuildLabel({ gitCommit: SHA, gitDirty: null }), '0123456');
  assert.equal(formatBuildLabel({ gitCommit: SHA, gitDirty: true }), '0123456-dirty');
  assert.equal(formatBuildLabel({ gitCommit: null, gitDirty: null }), null);
});

const gitAvailable = spawnSync('git', ['--version'], { encoding: 'utf8' }).status === 0;

function git(cwd, ...args) {
  const result = spawnSync('git', ['-c', 'user.name=Build Info Test', '-c', 'user.email=test@example.invalid',
    '-c', 'commit.gpgsign=false', '-c', 'init.defaultBranch=main', ...args], { cwd, encoding: 'utf8' });
  assert.equal(result.status, 0, result.stderr);
  return result.stdout.trim();
}

test('readGitSource reads a real checkout', { skip: !gitAvailable && 'git is not installed' }, async (t) => {
  const repo = tempDir(t);
  git(repo, 'init', '-q');
  fs.writeFileSync(path.join(repo, '.gitignore'), 'ignored.txt\n');
  fs.writeFileSync(path.join(repo, 'main.js'), 'one\n');
  git(repo, 'add', '.');
  git(repo, 'commit', '-q', '-m', 'first');
  const head = git(repo, 'rev-parse', 'HEAD');

  assert.deepEqual(await readGitSource({ appDir: repo }), { gitCommit: head, gitDirty: false });
  fs.writeFileSync(path.join(repo, 'ignored.txt'), 'ignored files do not count\n');
  assert.equal((await readGitSource({ appDir: repo })).gitDirty, false);
  fs.writeFileSync(path.join(repo, 'notes.txt'), 'untracked files do\n');
  assert.equal((await readGitSource({ appDir: repo })).gitDirty, true);
  fs.rmSync(path.join(repo, 'notes.txt'));
  fs.writeFileSync(path.join(repo, 'main.js'), 'two\n');
  assert.deepEqual(await readGitSource({ appDir: repo }), { gitCommit: head, gitDirty: true });

  // A folder inside the checkout is not the app's own checkout.
  fs.mkdirSync(path.join(repo, 'app'));
  assert.deepEqual(await readGitSource({ appDir: path.join(repo, 'app') }), { gitCommit: null, gitDirty: null });
});

test('readGitSource reports nulls for a folder that is not a checkout', { skip: !gitAvailable && 'git is not installed' }, async (t) => {
  const dir = tempDir(t);
  // GIT_CEILING_DIRECTORIES keeps git from finding a repository above the temp folder.
  const previous = process.env.GIT_CEILING_DIRECTORIES;
  process.env.GIT_CEILING_DIRECTORIES = path.dirname(dir);
  t.after(() => {
    if (previous === undefined) delete process.env.GIT_CEILING_DIRECTORIES;
    else process.env.GIT_CEILING_DIRECTORIES = previous;
  });
  assert.deepEqual(await readGitSource({ appDir: dir }), { gitCommit: null, gitDirty: null });
  assert.equal(await runGit(['status'], path.join(dir, 'missing')), null);
});
