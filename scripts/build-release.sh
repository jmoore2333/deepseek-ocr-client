#!/bin/bash
# Build the release installers for this host: the macOS DMG (Apple silicon) or the
# Linux AppImage and .deb (x64). Windows uses scripts/build-release.ps1.
#
# Usage:
#   bash scripts/build-release.sh
#
# Environment:
#   FORCE_UV_DOWNLOAD=0   reuse an existing runtime/uv (offline builds). By default the
#                         uv version pinned in scripts/download-uv.sh is downloaded, so a
#                         stale runtime/uv or a different uv on PATH never ends up in a
#                         release. The build refuses a uv that does not match the pin.
#   LINUX_TARGETS="deb"   build only some Linux targets (default: the targets in
#                         package.json, AppImage and deb).
#   ELECTRON_BUILDER_CACHE  electron-builder download cache (default .cache/electron-builder).
#   DEEPSEEK_OCR_ALLOW_DIRTY_BUILD=1  build although the working tree has uncommitted or
#                         untracked files (refused otherwise, because the installers
#                         would claim a commit they do not match; the packaged
#                         package.json then records "gitDirty": true). Testing only.
#
# Output: dist/DeepSeek-OCR-2-Client-<version>-<os>-<arch>.<ext> and dist/SHA256SUMS.txt.
# Older releases already in dist/ are kept. Nothing is published.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "=============================================="
echo "  DeepSeek-OCR-2 Client release build"
echo "=============================================="
echo "Project root: $PROJECT_ROOT"
echo ""

cd "$PROJECT_ROOT"

OS="$(uname -s)"
case "$OS" in
  Darwin) DIST_ARGS=(--mac) ;;
  Linux)
    DIST_ARGS=(--linux)
    if [[ -n "${LINUX_TARGETS:-}" ]]; then
      read -r -a LINUX_TARGET_ARGS <<< "$LINUX_TARGETS"
      DIST_ARGS+=("${LINUX_TARGET_ARGS[@]}")
      echo "Linux targets: $LINUX_TARGETS"
    fi
    ;;
  *)
    echo "Unsupported OS for this script: $OS (use scripts/build-release.ps1 on Windows)"
    exit 1
    ;;
esac

echo "=== Step 1/3: Staging the pinned uv runtime binary ==="
FORCE_UV_DOWNLOAD="${FORCE_UV_DOWNLOAD:-1}" bash "$SCRIPT_DIR/download-uv.sh"
echo ""

echo "=== Step 2/3: Installing Node dependencies from package-lock.json (npm ci) ==="
npm ci
echo ""

echo "=== Step 3/3: Building installers (node scripts/dist.js ${DIST_ARGS[*]}) ==="
export CSC_IDENTITY_AUTO_DISCOVERY="${CSC_IDENTITY_AUTO_DISCOVERY:-false}"
export ELECTRON_BUILDER_CACHE="${ELECTRON_BUILDER_CACHE:-$PROJECT_ROOT/.cache/electron-builder}"
mkdir -p "$ELECTRON_BUILDER_CACHE"
node "$SCRIPT_DIR/dist.js" "${DIST_ARGS[@]}"
echo ""

echo "Build complete. Artifacts and SHA256SUMS.txt are in: $PROJECT_ROOT/dist"
