#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLUGIN_DIR="${REPO_ROOT}/readfish_plugin"

if [[ -z "${READFISH_PACKAGE_DIR:-}" ]]; then
    READFISH_PACKAGE_DIR="$(python - <<'PY'
import pathlib
import readfish
print(pathlib.Path(readfish.__file__).resolve().parent)
PY
)"
fi

echo "Installing ViroCatch readfish patch"
echo "Repository: ${REPO_ROOT}"
echo "Readfish package: ${READFISH_PACKAGE_DIR}"

test -d "${READFISH_PACKAGE_DIR}/plugins"
test -d "${READFISH_PACKAGE_DIR}/entry_points"

cp "${PLUGIN_DIR}/_config.py" "${READFISH_PACKAGE_DIR}/_config.py"
cp "${PLUGIN_DIR}/_statistics.py" "${READFISH_PACKAGE_DIR}/_statistics.py"
cp "${PLUGIN_DIR}/_mappy.py" "${READFISH_PACKAGE_DIR}/plugins/_mappy.py"
cp "${PLUGIN_DIR}/utils.py" "${READFISH_PACKAGE_DIR}/plugins/utils.py"
cp "${PLUGIN_DIR}/targets.py" "${READFISH_PACKAGE_DIR}/entry_points/targets.py"
cp "${PLUGIN_DIR}/virocatch.py" "${READFISH_PACKAGE_DIR}/plugins/virocatch.py"

echo "Done. Test with:"
echo "  python -c \"from readfish.plugins.virocatch import Aligner; print('virocatch plugin ok')\""
