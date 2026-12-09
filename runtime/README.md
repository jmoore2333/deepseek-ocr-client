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

## Proxies and TLS-inspecting networks

There is no settings screen for these yet; setup and the backend take them
from the environment the app is started with.

- Proxy: when no proxy variable is set, the app asks the operating system
  (including PAC scripts) for the proxy of `pypi.org` and `huggingface.co`
  and passes it to uv and to the backend as `HTTPS_PROXY`/`HTTP_PROXY`. Set
  `HTTPS_PROXY`, `HTTP_PROXY`, `ALL_PROXY` and `NO_PROXY` to override it
  (loopback is always added to `NO_PROXY`).
- Certificates: setup's uv trusts the operating system's certificate store
  (`UV_SYSTEM_CERTS=1`), so a corporate root CA installed there is enough for
  setup; `SSL_CERT_FILE` points uv at a PEM bundle instead. The backend
  and the model download (`backend/model_store.py --download-worker`, a
  separate process) verify TLS against the OS store too (`truststore`, in
  every runtime lock). `REQUESTS_CA_BUNDLE` adds a PEM file with the
  corporate root CA to it (`huggingface_hub` downloads through `requests`).
- Xet downloads: the model download sets `HF_HUB_DISABLE_XET=1` unless it is
  already set, so Xet-backed files (the weights) are downloaded over plain
  HTTPS too: through the OS certificate store and the proxy settings above,
  and a cancelled or interrupted download continues from the partial file.
  The `hf-xet` client in the locks starts a file over and uses its own TLS
  stack, which `truststore` and `REQUESTS_CA_BUNDLE` do not configure.
  `HF_HUB_DISABLE_XET=0` turns it back on.
- Mirrors: `HF_ENDPOINT` (model download) and `UV_PYTHON_INSTALL_MIRROR`
  (CPython download; uv still checks its SHA-256) pass through. A custom
  package index is not supported: setup only installs the hash-locked
  packages from PyPI and the PyTorch index, and drops `UV_INDEX_URL` and the
  other `UV_*` settings.

A Finder, Dock or Start-menu launch does not see variables exported in a
shell profile; start the app from a shell that has them (or set them for the
user session) when the OS proxy and certificate settings are not enough. For
example, on macOS:

```bash
SSL_CERT_FILE="$HOME/company-root.pem" REQUESTS_CA_BUNDLE="$HOME/company-root.pem" \
  "/Applications/DeepSeek-OCR-2 Client.app/Contents/MacOS/DeepSeek-OCR-2 Client"
```
