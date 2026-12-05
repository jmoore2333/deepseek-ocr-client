#!/usr/bin/env node
/* eslint-disable no-console */
// Copies the browser builds of the renderer's third-party libraries from
// node_modules into vendor/, where index.html loads them as classic scripts
// (the preload stays free of Node modules). The copies keep their license
// headers; versions and hashes are recorded in vendor/VERSIONS.json.
//
//   node scripts/update-vendor.js          refresh vendor/ after an npm update
//   node scripts/update-vendor.js --check  exit 1 if vendor/ is out of date

const crypto = require('crypto');
const fs = require('fs');
const path = require('path');

const projectRoot = path.resolve(__dirname, '..');
const vendorDir = path.join(projectRoot, 'vendor');

const LIBRARIES = [
  {
    name: 'marked',
    source: 'marked.min.js',
    target: 'marked.min.js',
    licenses: [{ source: 'LICENSE.md', target: 'marked.LICENSE.md' }],
    global: 'marked'
  },
  {
    name: 'dompurify',
    source: path.join('dist', 'purify.min.js'),
    target: 'purify.min.js',
    licenses: [
      { source: 'LICENSE', target: 'purify.LICENSE' },
      { source: 'LICENSE-MPL', target: 'purify.LICENSE-MPL' }
    ],
    global: 'DOMPurify'
  }
];

function sha256(content) {
  return crypto.createHash('sha256').update(content).digest('hex');
}

// Read straight from node_modules: package "exports" maps may hide these files.
function packageDir(name) {
  const dir = path.join(projectRoot, 'node_modules', name);
  if (!fs.existsSync(path.join(dir, 'package.json'))) {
    throw new Error(`${name} is not installed; run npm ci first`);
  }
  return dir;
}

// The source map is not vendored, so drop the comment that points at it.
function stripSourceMapComment(code) {
  return code.replace(/\n?\/\/# sourceMappingURL=\S+\s*$/, '\n');
}

function buildOutputs() {
  const files = new Map();
  const versions = {};
  for (const library of LIBRARIES) {
    const dir = packageDir(library.name);
    const manifest = JSON.parse(fs.readFileSync(path.join(dir, 'package.json'), 'utf-8'));
    const code = stripSourceMapComment(fs.readFileSync(path.join(dir, library.source), 'utf-8'));
    if (!/^\/\*[*!][\s\S]*?licen[cs]e/i.test(code.slice(0, 500))) {
      throw new Error(`${library.name}/${library.source} does not start with a license header`);
    }
    files.set(library.target, code);
    for (const license of library.licenses) {
      files.set(license.target, fs.readFileSync(path.join(dir, license.source), 'utf-8'));
    }
    versions[library.name] = {
      version: manifest.version,
      license: manifest.license,
      source: `${library.name}/${library.source.split(path.sep).join('/')}`,
      file: library.target,
      global: library.global,
      sha256: sha256(code)
    };
  }
  files.set('VERSIONS.json', `${JSON.stringify(versions, null, 2)}\n`);
  return files;
}

function main() {
  const checkOnly = process.argv.includes('--check');
  const files = buildOutputs();
  const stale = [...files].filter(([name, content]) => {
    const target = path.join(vendorDir, name);
    return !fs.existsSync(target) || fs.readFileSync(target, 'utf-8') !== content;
  });

  if (checkOnly) {
    if (stale.length) {
      console.error(`[vendor] Out of date: ${stale.map(([name]) => name).join(', ')}. Run: node scripts/update-vendor.js`);
      process.exit(1);
    }
    console.log('[vendor] vendor/ matches node_modules.');
    return;
  }

  fs.mkdirSync(vendorDir, { recursive: true });
  for (const [name, content] of stale) {
    fs.writeFileSync(path.join(vendorDir, name), content, 'utf-8');
    console.log(`[vendor] Updated vendor/${name}`);
  }
  if (!stale.length) {
    console.log('[vendor] vendor/ is already up to date.');
  }
}

main();
