'use strict';
// build-info.json in the packaged app's resources folder. The afterPack hook
// (scripts/after-pack.js) writes it, the build smoke tests check it through
// inspectPackagedApp, and the app reads it with lib/build-info.js for the
// diagnostics export and the About panel. Build-time only.
const fs = require('fs');
const path = require('path');
const { BUILD_INFO_FILE, BUILD_INFO_SCHEMA, createBuildInfo, parseBuildInfo } = require('../../lib/build-info');

// The source of this build: what scripts/dist.js passed as -c.extraMetadata
// (gitCommit, gitDirty), or for a plain electron-builder run the checkout itself.
// resolveSource(projectDir) returns { commit, dirty } (package-inspection's resolveBuildCommit).
function resolvePackSource(packager, resolveSource) {
  const extraMetadata = (packager.config && packager.config.extraMetadata) || {};
  if (extraMetadata.gitCommit !== undefined) {
    return { gitCommit: extraMetadata.gitCommit, gitDirty: extraMetadata.gitDirty };
  }
  const { commit, dirty } = resolveSource(packager.projectDir);
  return { gitCommit: commit, gitDirty: dirty };
}

/**
 * Writes <resources>/build-info.json for the app electron-builder just packed.
 * context is the afterPack context ({ packager, appOutDir }). Returns { filePath, info }.
 */
function writePackagedBuildInfo(context, { resolveSource }) {
  const { packager, appOutDir } = context;
  const info = createBuildInfo({ version: packager.appInfo.version, ...resolvePackSource(packager, resolveSource) });
  const filePath = path.join(packager.getResourcesDir(appOutDir), BUILD_INFO_FILE);
  fs.writeFileSync(filePath, `${JSON.stringify(info, null, 2)}\n`);
  return { filePath, info };
}

/**
 * Checks the text of a packaged build-info.json (null when the file is missing)
 * against the build. expectedCommit null skips the commit; expectedDirty
 * true/false is compared, null skips it. Returns { failures, notes }.
 */
function checkPackagedBuildInfo({ text, expectedVersion, expectedCommit, expectedDirty = null }) {
  const failures = [];
  const notes = [];
  const label = `resources/${BUILD_INFO_FILE}`;
  if (text === null || text === undefined) {
    failures.push(`${label} is missing (the diagnostics export would not name the source commit)`);
    return { failures, notes };
  }
  let record;
  try {
    record = JSON.parse(text);
  } catch (error) {
    failures.push(`${label} is not valid JSON: ${error.message}`);
    return { failures, notes };
  }
  if (!record || typeof record !== 'object' || Array.isArray(record)) {
    failures.push(`${label} is not a JSON object`);
    return { failures, notes };
  }
  if (record.schema !== BUILD_INFO_SCHEMA) {
    failures.push(`${label} has schema ${JSON.stringify(record.schema)}, expected ${BUILD_INFO_SCHEMA}`);
  }
  if (record.version !== expectedVersion) {
    failures.push(`${label} records version ${JSON.stringify(record.version)}, expected ${expectedVersion}`);
  }
  if (expectedCommit) {
    if (record.gitCommit !== expectedCommit) {
      failures.push(`${label} records gitCommit ${JSON.stringify(record.gitCommit)}, expected HEAD ${expectedCommit}`);
    }
  } else {
    notes.push(`git is unavailable; the gitCommit in ${label} was not compared`);
  }
  if (typeof expectedDirty === 'boolean' && record.gitDirty !== expectedDirty) {
    failures.push(`${label} records gitDirty ${JSON.stringify(record.gitDirty)}, expected ${expectedDirty}`);
  }
  // The app must read back exactly what was written: it ignores a record it cannot
  // parse and reports null for a commit that is not a full object name.
  if (!failures.length) {
    const read = parseBuildInfo(text, expectedVersion);
    if (!read || read.gitCommit !== record.gitCommit || read.gitDirty !== record.gitDirty) {
      failures.push(`${label} is not read back as written by the app: ${JSON.stringify(read)}`);
    }
  }
  if (!failures.length) {
    notes.push(`${label}: version ${record.version}, gitCommit ${record.gitCommit}, gitDirty ${record.gitDirty}`);
  }
  return { failures, notes };
}

module.exports = {
  checkPackagedBuildInfo,
  resolvePackSource,
  writePackagedBuildInfo
};
