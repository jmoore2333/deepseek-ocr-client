#!/usr/bin/env bash
# DeepSeek OCR development launcher for macOS and Linux.
#
# Runs start.py, which installs the pinned Python version and the locked
# dependencies into ./venv itself, so any Python 3.9 or newer can run it.
# Arguments are passed on (for example: ./start-client.sh --setup-only).
set -euo pipefail
cd "$(dirname "$0")"

PYTHON_CMD=""
for candidate in python3 python3.13 python3.12 python3.11 python3.10 python3.9 /usr/bin/python3; do
    if command -v "$candidate" > /dev/null 2>&1 &&
        "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 9))' > /dev/null 2>&1; then
        PYTHON_CMD="$candidate"
        break
    fi
done

if [ -z "$PYTHON_CMD" ]; then
    echo "ERROR: Python 3.9 or newer is needed to run start.py."
    echo "  macOS: xcode-select --install (or https://www.python.org/downloads/)"
    echo "  Ubuntu/Debian: sudo apt install python3"
    exit 1
fi

exec "$PYTHON_CMD" start.py "$@"
