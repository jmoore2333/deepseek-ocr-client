'use strict';
// electron-builder beforePack hook (package.json build.beforePack).
// Refuses to package without the bundled uv for the target platform/architecture:
// first-run setup cannot install Python without it, so such a build is broken.
// When the host can run the target binary, its version must match the pin in
// scripts/download-uv.sh (download-uv.ps1 for Windows).
const path = require('path');
const { Arch } = require('electron-builder');
const { uvBinaryName } = require('./lib/build-checks');
const { canExecuteOnHost, inspectUvBinary, readPinnedUvVersion } = require('./lib/package-inspection');

module.exports = async function beforePack(context) {
  const platform = context.electronPlatformName;
  const arch = Arch[context.arch];
  const projectRoot = context.packager.projectDir;
  const pin = readPinnedUvVersion(projectRoot, platform);
  for (const warning of pin.warnings) {
    console.warn(`[before-pack] warning: ${warning}`);
  }
  const uvName = uvBinaryName(platform);
  const { problems, notes } = inspectUvBinary({
    filePath: path.join(projectRoot, 'runtime', uvName),
    label: `runtime/${uvName}`,
    platform,
    arch,
    pinnedVersion: pin.version,
    execute: canExecuteOnHost(platform, arch)
  });
  for (const note of notes) {
    console.log(`[before-pack] ${note}`);
  }
  if (problems.length) {
    throw new Error(`Cannot package for ${platform}-${arch}:\n  - ${problems.join('\n  - ')}`);
  }
};
