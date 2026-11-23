#!/usr/bin/env bash
set -euo pipefail

if (( $# > 2 )); then
    echo "Usage: $0 [output-directory] [checksum-manifest]" >&2
    exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_DIR="${1:-${REPO_ROOT}/runs/environment_capture}"
CHECKSUM_MANIFEST="${2:-${REPO_ROOT}/assets/checksums.sha256}"
mkdir -p "${OUTPUT_DIR}"

uname -a >"${OUTPUT_DIR}/uname.txt"
cp /etc/os-release "${OUTPUT_DIR}/os-release"
git -C "${REPO_ROOT}" rev-parse HEAD >"${OUTPUT_DIR}/git_commit.txt"
git -C "${REPO_ROOT}" status --short >"${OUTPUT_DIR}/git_status.txt"
python --version >"${OUTPUT_DIR}/python_version.txt" 2>&1
python -m pip freeze >"${OUTPUT_DIR}/pip_freeze.txt"
if command -v readfish >/dev/null 2>&1; then
    readfish --version >"${OUTPUT_DIR}/readfish_version.txt" 2>&1 \
        || printf '%s\n' "readfish --version failed" >>"${OUTPUT_DIR}/readfish_version.txt"
else
    printf '%s\n' "readfish is not installed or is not on PATH" >"${OUTPUT_DIR}/readfish_version.txt"
fi
if command -v dpkg-query >/dev/null 2>&1; then
    dpkg-query -W >"${OUTPUT_DIR}/dpkg_packages.txt" 2>&1 \
        || printf '%s\n' "dpkg-query failed" >>"${OUTPUT_DIR}/dpkg_packages.txt"
else
    printf '%s\n' "dpkg-query is not available on this system" >"${OUTPUT_DIR}/dpkg_packages.txt"
fi
if command -v nvidia-smi >/dev/null 2>&1; then
    if ! nvidia-smi -q >"${OUTPUT_DIR}/nvidia_smi.txt" 2>&1; then
        echo "WARNING: NVIDIA status capture failed; inspect nvidia_smi.txt." >&2
    fi
else
    printf '%s\n' "nvidia-smi is not available on this system" >"${OUTPUT_DIR}/nvidia_smi.txt"
fi

if command -v conda >/dev/null 2>&1; then
    conda env export --no-builds >"${OUTPUT_DIR}/conda_environment.yml"
    conda list --explicit >"${OUTPUT_DIR}/conda_explicit.txt"
fi

if [[ -f "${CHECKSUM_MANIFEST}" ]]; then
    if ! (
        cd "$(dirname "${CHECKSUM_MANIFEST}")"
        sha256sum -c "$(basename "${CHECKSUM_MANIFEST}")"
    ) >"${OUTPUT_DIR}/asset_checksum_validation.txt" 2>&1; then
        echo "WARNING: Asset checksum verification failed; inspect asset_checksum_validation.txt." >&2
    fi
else
    printf 'Checksum manifest not found: %s\n' "${CHECKSUM_MANIFEST}" \
        >"${OUTPUT_DIR}/asset_checksum_validation.txt"
    echo "WARNING: Asset checksums were not verified; the manifest is missing." >&2
fi

echo "Captured environment in ${OUTPUT_DIR}"
