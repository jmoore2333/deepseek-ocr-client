'use strict';

// The Claude Code marketplaces that install the plugin in mcp-plugin/:
// - .claude-plugin/marketplace.json at the repository root, for
//   `/plugin marketplace add jmoore2333/deepseek-ocr-client`;
// - mcp-plugin/.claude-plugin/marketplace.json, for a local copy of that folder.
// Claude Code installs an entry by its name and reads the version from the
// plugin's own plugin.json, so a stale name or version in a marketplace
// breaks installs or hides updates. The plugin ships with the app, so its
// version follows package.json.

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');

const ROOT = path.resolve(__dirname, '..', '..');
const PLUGIN_DIR = path.join(ROOT, 'mcp-plugin');
const ROOT_MARKETPLACE = path.join(ROOT, '.claude-plugin', 'marketplace.json');
const LOCAL_MARKETPLACE = path.join(PLUGIN_DIR, '.claude-plugin', 'marketplace.json');
// Claude Code's rule for each part of a plugin id (plugin@marketplace).
const ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]*$/;

function readJson(filePath) {
  return JSON.parse(fs.readFileSync(filePath, 'utf8'));
}

// The marketplace root is the folder that holds .claude-plugin/.
function marketplaceRoot(marketplacePath) {
  return path.dirname(path.dirname(marketplacePath));
}

// Problems with one entry of a marketplace whose plugins are folders inside it.
function entryProblems(entry, rootDir) {
  const problems = [];
  if (typeof entry.name !== 'string' || !ID_PATTERN.test(entry.name)) {
    problems.push(`name ${JSON.stringify(entry.name)} is not a valid plugin id`);
  }
  const source = entry.source;
  if (typeof source !== 'string' || !(source === '.' || source.startsWith('./'))) {
    return [...problems, `source ${JSON.stringify(source)} must be a path starting with ./`];
  }
  if (source.split('/').includes('..') || source.includes('\\')) {
    return [...problems, `source ${source} must stay inside the marketplace and use forward slashes`];
  }
  const pluginDir = path.resolve(rootDir, source);
  const manifestPath = path.join(pluginDir, '.claude-plugin', 'plugin.json');
  if (!fs.existsSync(manifestPath)) {
    return [...problems, `source ${source} has no .claude-plugin/plugin.json`];
  }
  const manifest = readJson(manifestPath);
  if (entry.name !== manifest.name) {
    problems.push(`entry name ${entry.name} differs from plugin.json name ${manifest.name}`);
  }
  if (entry.version !== undefined && entry.version !== manifest.version) {
    problems.push(`entry version ${entry.version} differs from plugin.json version ${manifest.version}`);
  }
  return problems;
}

function marketplaceProblems(marketplacePath) {
  const marketplace = readJson(marketplacePath);
  const problems = [];
  if (typeof marketplace.name !== 'string' || !ID_PATTERN.test(marketplace.name) || marketplace.name.includes('..')) {
    problems.push(`marketplace name ${JSON.stringify(marketplace.name)} is not valid`);
  }
  if (!marketplace.owner || typeof marketplace.owner.name !== 'string' || !marketplace.owner.name.trim()) {
    problems.push('owner.name is required');
  }
  if (!Array.isArray(marketplace.plugins) || marketplace.plugins.length === 0) {
    return [...problems, 'plugins must list at least one plugin'];
  }
  const names = marketplace.plugins.map((entry) => entry.name);
  if (new Set(names).size !== names.length) {
    problems.push(`duplicate plugin names: ${names.join(', ')}`);
  }
  for (const entry of marketplace.plugins) {
    problems.push(...entryProblems(entry, marketplaceRoot(marketplacePath)).map((problem) => `${entry.name}: ${problem}`));
  }
  return problems;
}

test('the repository marketplace installs the plugin in mcp-plugin/', () => {
  assert.deepEqual(marketplaceProblems(ROOT_MARKETPLACE), []);
  const marketplace = readJson(ROOT_MARKETPLACE);
  assert.equal(marketplace.name, 'deepseek-ocr-client');
  assert.deepEqual(marketplace.plugins.map((entry) => entry.source), ['./mcp-plugin']);
  const manifest = readJson(path.join(PLUGIN_DIR, '.claude-plugin', 'plugin.json'));
  const [entry] = marketplace.plugins;
  assert.equal(entry.name, manifest.name);
  assert.equal(entry.version, manifest.version, 'the entry states the version plugin.json has');
});

test('the local marketplace in mcp-plugin/ lists the same plugin', () => {
  assert.deepEqual(marketplaceProblems(LOCAL_MARKETPLACE), []);
  const local = readJson(LOCAL_MARKETPLACE);
  const repository = readJson(ROOT_MARKETPLACE);
  assert.notEqual(local.name, repository.name, 'a user cannot register two marketplaces with one name');
  assert.deepEqual(local.plugins.map((entry) => entry.name), repository.plugins.map((entry) => entry.name));
});

test('the plugin version is the app version', () => {
  const manifest = readJson(path.join(PLUGIN_DIR, '.claude-plugin', 'plugin.json'));
  const pkg = readJson(path.join(ROOT, 'package.json'));
  assert.equal(manifest.version, pkg.version, 'set mcp-plugin/.claude-plugin/plugin.json "version" with each release');
});

test('marketplaceProblems catches a wrong source, name or version', (t) => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'marketplace-test-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  fs.mkdirSync(path.join(root, 'plugin', '.claude-plugin'), { recursive: true });
  fs.writeFileSync(path.join(root, 'plugin', '.claude-plugin', 'plugin.json'), JSON.stringify({ name: 'demo', version: '2.0.0' }));
  fs.mkdirSync(path.join(root, '.claude-plugin'));
  const marketplacePath = path.join(root, '.claude-plugin', 'marketplace.json');
  const check = (plugins, extra = {}) => {
    fs.writeFileSync(marketplacePath, JSON.stringify({ name: 'demo-market', owner: { name: 'Owner' }, plugins, ...extra }));
    return marketplaceProblems(marketplacePath).join('\n');
  };

  assert.equal(check([{ name: 'demo', source: './plugin', version: '2.0.0' }]), '');
  assert.equal(check([{ name: 'demo', source: './plugin' }]), '');
  assert.match(check([{ name: 'demo', source: './plugin', version: '1.0.0' }]), /entry version 1\.0\.0 differs from plugin\.json version 2\.0\.0/);
  assert.match(check([{ name: 'other', source: './plugin' }]), /entry name other differs from plugin\.json name demo/);
  assert.match(check([{ name: 'demo', source: './missing' }]), /source \.\/missing has no \.claude-plugin\/plugin\.json/);
  assert.match(check([{ name: 'demo', source: 'plugin' }]), /must be a path starting with \.\//);
  assert.match(check([{ name: 'demo', source: './plugin/../plugin' }]), /must stay inside the marketplace/);
  assert.match(check([{ name: 'demo', source: './plugin' }, { name: 'demo', source: './plugin' }]), /duplicate plugin names/);
  assert.match(check([{ name: 'demo plugin', source: './plugin' }]), /is not a valid plugin id/);
  assert.match(check([], {}), /plugins must list at least one plugin/);
  assert.match(check([{ name: 'demo', source: './plugin' }], { name: 'bad name' }), /marketplace name "bad name" is not valid/);
  assert.match(check([{ name: 'demo', source: './plugin' }], { owner: {} }), /owner\.name is required/);
});
