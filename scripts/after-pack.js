'use strict';
// electron-builder afterPack hook (package.json build.afterPack).
//
// Every platform: writes <resources>/build-info.json ({ schema, version, gitCommit,
// gitDirty }), which the app reports in its diagnostics export and About panel.
// The source is what scripts/dist.js passed as -c.extraMetadata, or the checkout
// itself for a plain electron-builder run. It is written before the macOS seal below.
//
// macOS: electron-builder skips signing when no certificate is configured
// (CSC_IDENTITY_AUTO_DISCOVERY=false), which leaves Electron's original signature
// on a bundle whose resources changed. Gatekeeper then reports a downloaded app as
// "damaged and can't be opened", a hard block without an "Open Anyway" path.
// Re-sealing the finished bundle ad-hoc turns that into the ordinary
// unidentified-developer prompt (docs/install.md explains the first launch).
//
// afterPack runs after every file, including extraResources such as runtime/uv,
// has been copied and before the DMG is built. A later real signing step (Developer
// ID) simply replaces this signature.
const path = require('path');
const { assessFuseFlipAfterSeal } = require('./lib/build-checks');
const { writePackagedBuildInfo } = require('./lib/build-info-file');
const { adHocSignMacApp, resolveBuildCommit, verifyCodesign } = require('./lib/package-inspection');

module.exports = async function afterPack(context) {
  const { filePath, info } = writePackagedBuildInfo(context, { resolveSource: resolveBuildCommit });
  console.log(`[after-pack] wrote ${filePath}: version ${info.version}, gitCommit ${info.gitCommit}, gitDirty ${info.gitDirty}`);

  if (context.electronPlatformName !== 'darwin') {
    return;
  }
  const appPath = path.join(context.appOutDir, `${context.packager.appInfo.productFilename}.app`);
  if (process.platform !== 'darwin') {
    throw new Error('macOS builds must be made on macOS: the ad-hoc re-seal needs codesign.');
  }

  const fuseAssessment = assessFuseFlipAfterSeal(context.packager.config, process.env);
  const fuseMessage =
    'build.electronFuses flips fuses after afterPack, which breaks this ad-hoc seal. ' +
    'Set build.electronFuses.resetAdHocDarwinSignature to true so the app is re-sealed after the flip.';
  if (fuseAssessment === 'error') {
    throw new Error(fuseMessage);
  }
  if (fuseAssessment === 'warn') {
    console.warn(`[after-pack] warning: ${fuseMessage} (ignore this if a signing identity signs the app afterwards)`);
  }

  console.log(`[after-pack] Ad-hoc signing ${appPath}`);
  adHocSignMacApp(appPath);
  // dist.js and the smoke tests check the final bundle again, Gatekeeper verdict included.
  const { problems } = verifyCodesign(appPath);
  if (problems.length) {
    throw new Error(`Ad-hoc seal did not verify: ${problems.join('; ')}`);
  }
  console.log('[after-pack] codesign --verify --deep --strict passed');
};
