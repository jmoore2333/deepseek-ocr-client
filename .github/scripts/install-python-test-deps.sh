#!/usr/bin/env bash
# CI only: installs what the backend tests (tests/backend), scripts/test-backend-helpers.py
# and the MCP server and its tests need, without a model framework (no torch, no MLX).
#
# The source of truth is requirements/locks/base-universal.txt, the hash lock of the
# backend and MCP dependencies without a model framework that the runtime pins keep
# (requirements/README.md). It is installed exactly (--require-hashes --no-deps, like
# `uv pip sync`), so CI tests the versions that lock pins and needs no hand-kept
# package list. Until that lock exists, a fallback list is installed: the backend's
# and MCP server's direct imports, including those of the model store
# (huggingface_hub, requests), with the bounds of requirements/base.in and
# requirements/mcp.in.
#
# Either way `pip check` must pass, so a lock that misses a dependency fails here.
set -euo pipefail

LOCK=requirements/locks/base-universal.txt

python -m pip install --upgrade pip
if [[ -f "$LOCK" ]]; then
  echo "Installing $LOCK (hash-checked)"
  python -m pip install --require-hashes --no-deps -r "$LOCK"
else
  echo "::notice title=Python test dependencies::$LOCK does not exist yet; installing the fallback list"
  python -m pip install \
    "flask>=3.1.3" \
    "pillow>=12.3.0,<13" \
    "numpy>=2.0" \
    "pypdfium2>=5.8.0,<6" \
    "pypdf>=6.21.4,<7" \
    "huggingface-hub>=0.36.2,<1.0" \
    "requests>=2.32.5" \
    "mcp[cli]>=1.27.1,<2" \
    "httpx>=0.28.1"
fi
python -m pip check
