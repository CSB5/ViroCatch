#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLUGIN_DIR="${REPO_ROOT}/readfish_plugin"
REQUIRED_READFISH_VERSION="2024.3.0"

if [[ -z "${READFISH_PACKAGE_DIR:-}" ]]; then
    if ! READFISH_PACKAGE_DIR="$(python - 2>/dev/null <<'PY'
import pathlib
import readfish
print(pathlib.Path(readfish.__file__).resolve().parent)
PY
)"; then
        echo "ERROR: Could not import Readfish in the active Python environment." >&2
        echo 'Install the Readfish dependencies with: python -m pip install -e ".[readfish]"' >&2
        exit 1
    fi
fi

echo "Installing ViroCatch readfish patch"
echo "Repository: ${REPO_ROOT}"
echo "Readfish package: ${READFISH_PACKAGE_DIR}"

if [[ ! -d "${READFISH_PACKAGE_DIR}" ]]; then
    echo "ERROR: Readfish package directory does not exist: ${READFISH_PACKAGE_DIR}" >&2
    exit 1
fi
if [[ ! -d "${READFISH_PACKAGE_DIR}/plugins" ]]; then
    echo "ERROR: Expected Readfish plugins directory is absent: ${READFISH_PACKAGE_DIR}/plugins" >&2
    exit 1
fi
if [[ ! -d "${READFISH_PACKAGE_DIR}/entry_points" ]]; then
    echo "ERROR: Expected Readfish entry_points directory is absent: ${READFISH_PACKAGE_DIR}/entry_points" >&2
    exit 1
fi
if ! INSTALLED_READFISH_VERSION="$(python - "${READFISH_PACKAGE_DIR}/__about__.py" 2>/dev/null <<'PY'
import ast
import pathlib
import sys

version_file = pathlib.Path(sys.argv[1])
tree = ast.parse(version_file.read_text(encoding="utf-8"), filename=str(version_file))
for node in tree.body:
    if not isinstance(node, ast.Assign):
        continue
    if not any(isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets):
        continue
    version = ast.literal_eval(node.value)
    if isinstance(version, str) and version:
        print(version)
        break
else:
    raise ValueError("Readfish __version__ was not found")
PY
)"; then
    echo "ERROR: Could not determine the Readfish version from ${READFISH_PACKAGE_DIR}/__about__.py." >&2
    echo "Expected Readfish ${REQUIRED_READFISH_VERSION}; no files were changed." >&2
    exit 1
fi
if [[ "${INSTALLED_READFISH_VERSION}" != "${REQUIRED_READFISH_VERSION}" ]]; then
    echo "ERROR: Unsupported Readfish version: ${INSTALLED_READFISH_VERSION}." >&2
    echo "Expected Readfish ${REQUIRED_READFISH_VERSION}; no files were changed." >&2
    exit 1
fi

echo "Readfish version: ${INSTALLED_READFISH_VERSION}"

cp "${PLUGIN_DIR}/_config.py" "${READFISH_PACKAGE_DIR}/_config.py"
cp "${PLUGIN_DIR}/_statistics.py" "${READFISH_PACKAGE_DIR}/_statistics.py"
cp "${PLUGIN_DIR}/_mappy.py" "${READFISH_PACKAGE_DIR}/plugins/_mappy.py"
cp "${PLUGIN_DIR}/utils.py" "${READFISH_PACKAGE_DIR}/plugins/utils.py"
cp "${PLUGIN_DIR}/targets.py" "${READFISH_PACKAGE_DIR}/entry_points/targets.py"
cp "${PLUGIN_DIR}/virocatch.py" "${READFISH_PACKAGE_DIR}/plugins/virocatch.py"

echo "Done. Test with:"
echo "  python -c \"from readfish.plugins.virocatch import Aligner; print('virocatch plugin ok')\""
