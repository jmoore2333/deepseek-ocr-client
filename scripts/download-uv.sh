#!/bin/bash
# Stage the pinned uv binary in runtime/uv for macOS (Apple Silicon) and Linux (x64).
#
# The packaged app uses this uv to install Python and the locked dependencies on
# first launch, so the binary is pinned to one version and verified against
# known SHA-256 digests (of the release archive and of the binary itself). A uv
# found on PATH is never used.
#
# Usage:
#   ./scripts/download-uv.sh
#
# Environment:
#   UV_ARCHIVE=/path/uv-<platform>.tar.gz  use a local copy of the release
#                                          archive (offline builds); still verified
#   FORCE_UV_DOWNLOAD=1                    replace runtime/uv even if it matches
#
# Keep UV_VERSION in sync with "uv_version" in requirements/runtime.json
# (tests/unit/runtime-pins.test.js checks it).

set -euo pipefail

UV_VERSION="0.13.13"
# sha256 of uv-<platform>.tar.gz from https://github.com/astral-sh/uv/releases/tag/0.13.13
SHA256_ARCHIVE_AARCH64_APPLE_DARWIN="9e859ab62a9ad9a37ad8f33bb6982fd1529f1d6cd166355b77eb30fec703a5e5"
SHA256_ARCHIVE_X86_64_UNKNOWN_LINUX_GNU="f5721ccf97321af0b405ca7d615a830a332848e3dfb293bcd93e95c829ab37a9"
# sha256 of the uv binary inside each archive
SHA256_BINARY_AARCH64_APPLE_DARWIN="e3884223f0cef50c8691167411c9607bc9f4dbf62f936a783abc8a5a250cde80"
SHA256_BINARY_X86_64_UNKNOWN_LINUX_GNU="fda5e412160c585c039bea2c455e43e7d1897f9894a2a76e5f6530fd8be7f313"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
RUNTIME_DIR="$PROJECT_ROOT/runtime"
TARGET_UV="$RUNTIME_DIR/uv"

OS="$(uname -s)"
ARCH="$(uname -m)"
case "$OS/$ARCH" in
  Darwin/arm64|Darwin/aarch64)
    PLATFORM="aarch64-apple-darwin"
    EXPECTED_ARCHIVE_SHA256="$SHA256_ARCHIVE_AARCH64_APPLE_DARWIN"
    EXPECTED_BINARY_SHA256="$SHA256_BINARY_AARCH64_APPLE_DARWIN"
    ;;
  Linux/x86_64|Linux/amd64)
    PLATFORM="x86_64-unknown-linux-gnu"
    EXPECTED_ARCHIVE_SHA256="$SHA256_ARCHIVE_X86_64_UNKNOWN_LINUX_GNU"
    EXPECTED_BINARY_SHA256="$SHA256_BINARY_X86_64_UNKNOWN_LINUX_GNU"
    ;;
  *)
    echo "Unsupported build platform: $OS/$ARCH." >&2
    echo "DeepSeek OCR supports Apple Silicon Macs and x64 Linux/Windows PCs." >&2
    exit 1
    ;;
esac

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

verify_version() {
  local reported
  reported="$("$1" --version)"
  echo "$reported"
  if [[ "$reported" != "uv $UV_VERSION "* && "$reported" != "uv $UV_VERSION" ]]; then
    echo "Expected uv $UV_VERSION, got: $reported" >&2
    return 1
  fi
}

mkdir -p "$RUNTIME_DIR"

if [[ "${FORCE_UV_DOWNLOAD:-0}" != "1" && -f "$TARGET_UV" ]]; then
  if [[ "$(sha256_of "$TARGET_UV")" == "$EXPECTED_BINARY_SHA256" ]]; then
    chmod +x "$TARGET_UV"
    echo "runtime/uv is already the pinned uv $UV_VERSION ($PLATFORM)."
    verify_version "$TARGET_UV"
    exit 0
  fi
  echo "runtime/uv is not the pinned uv $UV_VERSION for $PLATFORM; replacing it."
fi

ARCHIVE_NAME="uv-${PLATFORM}.tar.gz"
DOWNLOAD_URL="https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/${ARCHIVE_NAME}"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/uv-download.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

if [[ -n "${UV_ARCHIVE:-}" ]]; then
  echo "Using local archive: $UV_ARCHIVE"
  cp "$UV_ARCHIVE" "$TMP_DIR/$ARCHIVE_NAME"
else
  echo "Downloading uv $UV_VERSION for $PLATFORM..."
  if ! curl -fL --retry 3 --proto '=https' --tlsv1.2 "$DOWNLOAD_URL" -o "$TMP_DIR/$ARCHIVE_NAME"; then
    echo "Failed to download $DOWNLOAD_URL." >&2
    echo "For offline builds, set UV_ARCHIVE to a local copy of $ARCHIVE_NAME." >&2
    exit 1
  fi
fi

ACTUAL_ARCHIVE_SHA256="$(sha256_of "$TMP_DIR/$ARCHIVE_NAME")"
if [[ "$ACTUAL_ARCHIVE_SHA256" != "$EXPECTED_ARCHIVE_SHA256" ]]; then
  echo "Checksum mismatch for $ARCHIVE_NAME:" >&2
  echo "  expected $EXPECTED_ARCHIVE_SHA256" >&2
  echo "  actual   $ACTUAL_ARCHIVE_SHA256" >&2
  exit 1
fi

mkdir -p "$TMP_DIR/extract"
tar -xzf "$TMP_DIR/$ARCHIVE_NAME" -C "$TMP_DIR/extract"
UV_BIN="$TMP_DIR/extract/uv-${PLATFORM}/uv"
if [[ ! -f "$UV_BIN" ]]; then
  echo "The archive does not contain uv-${PLATFORM}/uv." >&2
  exit 1
fi
ACTUAL_BINARY_SHA256="$(sha256_of "$UV_BIN")"
if [[ "$ACTUAL_BINARY_SHA256" != "$EXPECTED_BINARY_SHA256" ]]; then
  echo "Checksum mismatch for the uv binary: expected $EXPECTED_BINARY_SHA256, got $ACTUAL_BINARY_SHA256" >&2
  exit 1
fi

# Install atomically: a half-copied runtime/uv must never be left behind.
cp "$UV_BIN" "$TARGET_UV.partial"
chmod +x "$TARGET_UV.partial"
mv -f "$TARGET_UV.partial" "$TARGET_UV"

echo "Staged uv binary: $TARGET_UV"
verify_version "$TARGET_UV"
