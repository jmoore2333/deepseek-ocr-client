# Release checklist

Releases are built by the **Release** workflow (`.github/workflows/release.yml`)
from a version tag, in clean GitHub-hosted runners. The workflow never publishes:
it creates a **draft** release, and a maintainer publishes it by hand after the
checks below. Do not upload installers built on a personal machine.

## 1. Prepare

- `main` is green in CI (unit, backend, MCP, e2e, build smoke, Linux packages).
- The Release workflow has passed on `main` for the platforms this release
  ships: **Actions > Release > Run workflow** with those platforms (see
  section 3). Do this before the first tag of a release: a failure found after
  tagging means a new version.
- `RELEASE_PLATFORMS` in `.github/workflows/release.yml` lists the platforms
  this release ships, and the release notes say the same.
- The two audit jobs (npm audit of the shipped Node packages, pip-audit of the
  Python locks) are green, or every advisory they still report is understood and
  mentioned in the release notes. pip-audit leaves out `transformers`, which is
  pinned for the model: review its advisories by hand.
- `package.json` `version` is the new version, and `CHANGELOG.md` has its entry
  with the release date. Set the date before tagging: the tag keeps the file as
  it is, and the release notes link to that copy.
- GitHub Issues are enabled (Settings > General > Features): SECURITY.md, the
  README and the release notes send people there.
- The uv pin in `scripts/download-uv.sh` and `scripts/download-uv.ps1` is the
  same version in both files and equals `uv_version` in
  `requirements/runtime.json` (the build and its checks compare the packaged
  uv with these pins).

## 2. Tag

```bash
git switch main && git pull --ff-only
git tag -a v2.1.0 -m "DeepSeek-OCR-2 Client 2.1.0"
git push origin v2.1.0
```

The tag must be `v` + the `package.json` version, or the workflow stops. Never
move or delete a tag that a published release uses; fix problems in a new
version instead.

## 3. Let the workflow build

For the tag, the workflow:

1. builds the platforms in `RELEASE_PLATFORMS`, out of macOS 15 (arm64 DMG),
   Windows (x64 NSIS installer) and Ubuntu 24.04 (x64 `.deb` and AppImage),
   with `npm ci`, the pinned uv and
   `npm run test:dist:host`, which also checks each build: bundled uv version,
   backend files, no Python bytecode or updater metadata, version and source
   commit (`gitCommit` in the packaged `package.json` and in
   `resources/build-info.json`), and on macOS the ad-hoc
   signature, `LSMinimumSystemVersion` 14.0 and the Gatekeeper verdict
   ("rejected" is expected for unsigned builds, "damaged" fails the build);
2. launches each build in an isolated profile, and installs and launches the
   `.deb`;
3. creates a draft release with those installers and one `SHA256SUMS.txt` that
   lists exactly them. If any platform fails, or a release for the tag already
   exists, it creates nothing.

A manual run (**Actions > Release > Run workflow**) does the same builds and
checks for the platforms you enter (default: all three) and keeps the
installers as workflow artifacts, without a release.

## 4. Check the draft

- Download every installer and `SHA256SUMS.txt`; `sha256sum --check SHA256SUMS.txt`
  passes.
- macOS (Apple silicon, macOS 14 or 15): the first launch follows
  [docs/install.md](install.md): "could not verify" and **Open Anyway**, never
  "is damaged". Setup completes and a document OCRs.
- Windows with an NVIDIA GPU (when the release includes Windows): SmartScreen
  **More info > Run anyway**, install, OCR a document, then uninstall: the
  data-folder question defaults to **No**.
- Linux with an NVIDIA GPU (when the release includes Linux):
  `sudo apt install ./...deb`, launch from the menu, OCR a document.

## 5. Publish

Replace the draft's notes with the release notes (changes, security fixes,
supported systems, a link to [docs/install.md](install.md)), then publish. Keep
the generated title and assets. The notes are drafted in
[docs/release-notes/](release-notes/) (`v<version>.md`); paste the installer
checksums from the draft's `SHA256SUMS.txt` into them first.

## Building locally

`bash scripts/build-release.sh` (macOS, Linux) and `scripts\build-release.ps1`
(Windows) produce the same files in `dist/` for testing. `npm run dist:mac`,
`dist:win` and `dist:linux` do the build step alone. They keep older releases in
`dist/`, embed the current commit and never publish.

Every build records its source in the packaged `package.json` and in
`resources/build-info.json`: `gitCommit` (the commit) and `gitDirty` (`true` if
the working tree had uncommitted or untracked, not ignored, files). **Export
Diagnostics** and, on macOS, the About panel show them. Installers are only
built from a clean working tree, so that `gitCommit` describes exactly what they
contain; commit or remove your changes first. For a throwaway test build of a dirty tree, set
`DEEPSEEK_OCR_ALLOW_DIRTY_BUILD=1` (`gitDirty` is then `true`); never publish
such a build. Unpacked `--dir` builds (`npm run test:build:smoke`) are always
allowed and record `gitDirty` too.
