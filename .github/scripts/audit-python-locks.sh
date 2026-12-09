#!/usr/bin/env bash
# CI only: audits every hash lock under requirements/locks/ with pip-audit, without
# installing anything (--disable-pip --no-deps reads the exact pins). Fails if any
# lock pins a version with a known vulnerability.
#
# Packages pinned on purpose despite known advisories are left out and named in a
# notice; review their advisories by hand whenever their pin changes:
#   - transformers: the DeepSeek-OCR-2 model code needs exactly 4.46.3
#     (requirements/base.in). Dependabot ignores it for the same reason.
# torch and torchvision CUDA builds (+cuXXX) are not on PyPI; pip-audit lists them
# as skipped.
set -euo pipefail

EXCLUDED=(transformers)

shopt -s nullglob
locks=(requirements/locks/*.txt)
if (( ${#locks[@]} == 0 )); then
  echo "No locks under requirements/locks; nothing to audit."
  exit 0
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

status=0
for lock in "${locks[@]}"; do
  filtered="$work/$(basename "$lock")"
  # Drop each excluded requirement together with its indented --hash and "# via" lines.
  awk -v names="${EXCLUDED[*]}" '
    BEGIN { n = split(names, list, " "); for (i = 1; i <= n; i++) skip[tolower(list[i])] = 1 }
    /^[^ \t#]/ { name = tolower($1); sub(/[=<>!~;[ ].*/, "", name); dropping = (name in skip) }
    !dropping { print }
  ' "$lock" > "$filtered"
  echo "::group::pip-audit $lock"
  if ! python -m pip_audit --disable-pip --no-deps --progress-spinner off -r "$filtered"; then
    status=1
    echo "::error title=pip-audit::$lock pins packages with known vulnerabilities"
  fi
  echo "::endgroup::"
done
echo "::notice title=pip-audit::Not audited (pinned on purpose, review by hand): ${EXCLUDED[*]}"
exit "$status"
