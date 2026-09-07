#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_DIR="${1:-${REPO_ROOT}/runs/environment_capture}"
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
    nvidia-smi -q >"${OUTPUT_DIR}/nvidia_smi.txt" 2>&1 || true
else
    printf '%s\n' "nvidia-smi is not available on this system" >"${OUTPUT_DIR}/nvidia_smi.txt"
fi

if command -v conda >/dev/null 2>&1; then
    conda env export --no-builds >"${OUTPUT_DIR}/conda_environment.yml"
    conda list --explicit >"${OUTPUT_DIR}/conda_explicit.txt"
fi

if [[ -f "${REPO_ROOT}/assets/checksums.sha256" ]]; then
    (
        cd "${REPO_ROOT}/assets"
        sha256sum -c checksums.sha256
    ) >"${OUTPUT_DIR}/asset_checksum_validation.txt" 2>&1 || true
else
    printf '%s\n' \
        "Deployment asset checksums have not been installed." \
        >"${OUTPUT_DIR}/asset_checksum_validation.txt"
fi

echo "Captured environment in ${OUTPUT_DIR}"
