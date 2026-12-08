# Python runtime pins

The OCR backend runs in a Python virtual environment that the app builds on
first launch (packaged app: `<data root>/python_env/venv`; development:
`./venv`, built by `start.py`). It is installed from a **hash lock**: every
package is pinned to an exact version and to the SHA-256 digests of its
files, and installed with `uv pip sync --require-hashes --no-build`, so a
compromised or changed upload cannot end up in the runtime and no package is
built from source on the user's machine.

| File | Purpose |
| --- | --- |
| `runtime.json` | Pinned CPython (3.11.18) and uv versions, and the runtime targets: which lock each OS/GPU combination uses, the GPU compute capability and NVIDIA driver range it serves, and size estimates for the disk check. Read by `main.js`, `start.py` and `scripts/compile-python-locks.js`. |
| `base.in` | Backend dependencies shared by every target (Flask, Pillow, the PDF libraries, transformers 4.46.3 and the Hugging Face stack), with security floors. |
| `mcp.in` | The MCP server's dependencies; part of every runtime lock. |
| `mlx.in` | Apple Silicon: `mlx`, `mlx-vlm` 0.5.0 and its dependencies. No torch. |
| `mlx-overrides.txt` | Lets the MLX lock keep transformers 4.46.3 although mlx-vlm 0.5.0 declares transformers 5 (explained in the file). |
| `torch-common.in`, `torch-cu124.in`, `torch-cu128.in` | NVIDIA: PyTorch 2.6.0 for CUDA 12.4 (compute capability 6.0-9.x) or PyTorch 2.7.1 for CUDA 12.8 (Blackwell, 10.x-12.x), plus what DeepSeek-OCR-2's remote code imports. |
| `locks/*.txt` | The compiled hash locks. Never edit by hand. |

Locks:

| Lock | Installed on |
| --- | --- |
| `locks/mlx-macos-arm64.txt` | Apple Silicon Macs, macOS 14+ |
| `locks/torch-cu124-windows-x64.txt`, `locks/torch-cu124-linux-x64.txt` | Windows/Linux x64, NVIDIA GPU with compute capability 6.0-9.x |
| `locks/torch-cu128-windows-x64.txt`, `locks/torch-cu128-linux-x64.txt` | Windows/Linux x64, NVIDIA Blackwell GPU (compute capability 10.x-12.x) |
| `locks/base-universal.txt` | Not installed by the app: backend + MCP dependencies without a model framework, for CI and MCP-only environments (`uv pip sync --require-hashes requirements/locks/base-universal.txt`) |

## Changing a dependency

1. Edit the `.in` file (and `runtime.json` if the change concerns Python,
   uv, a CUDA variant or its GPU/driver range). To pick up releases newer
   than `exclude_newer` in `runtime.json`, move that date forward.
2. Stage the pinned uv: `./scripts/download-uv.sh` (or `.ps1` on Windows).
3. Recompile: `node scripts/compile-python-locks.js`. The script checks the
   invariants the app relies on (hashes everywhere, certifi at or above
   `certifi_min`, transformers 4.46.3, mlx-vlm 0.5.0, no torch in the MLX
   lock, the right CUDA build of torch). `--check` verifies that the
   committed locks are up to date without rewriting them.
4. Commit the `.in` files and the locks together.

An installed runtime is updated in place (`uv pip sync`) the next time the app
starts, because the setup marker is keyed on the hash of the lock, not on the
app version. A change of the pinned Python version rebuilds the environment
next to the old one and swaps it in only after it verified.

`requirements.txt` in the repository root is an unpinned convenience list
(`base.in` + `mcp.in`) for ad-hoc environments; the app does not use it.
