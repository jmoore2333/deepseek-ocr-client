Runtime assets used by packaged builds.

- `uv` / `uv.exe` is the pinned uv release (see `uv_version` in
  `requirements/runtime.json`), staged at release build time by
  - `scripts/download-uv.sh` (Apple Silicon macOS, x64 Linux)
  - `scripts/download-uv.ps1` (x64 Windows)

  Both scripts download the release archive from GitHub (or take a local
  copy from `UV_ARCHIVE` for offline builds) and refuse it unless the SHA-256
  of the archive and of the binary match the digests pinned in the script.
  An existing `runtime/uv` is reused only if it is that exact binary; a uv
  found on `PATH` is never copied. The binary is not committed (`.gitignore`).

  To move to a newer uv: update the version and the four digests in both
  scripts (from the release's `sha256.sum` and the extracted binaries) and
  `uv_version` in `requirements/runtime.json`, then rerun
  `node scripts/compile-python-locks.js --check`.

On first launch the app uses this uv to install the pinned CPython and the
hash-locked dependencies (`requirements/locks/`) into
`<data root>/python_env`. Every uv call runs with `--no-config` and without
the user's `UV_*` settings, and `uv python install` is told not to touch the
user's PATH, shell profile or the Windows registry.
