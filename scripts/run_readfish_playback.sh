#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-}"
DEVICE="${DEVICE:-MS00000}"
RUN_NAME="${RUN_NAME:-playback_test}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/runs/${RUN_NAME}}"

case "${MODE}" in
    minimap)
        DEFAULT_TOML="${REPO_ROOT}/configs/readfish_minimap_control.toml"
        ;;
    virocatch)
        DEFAULT_TOML=""
        ;;
    *)
        echo "Usage: $0 {minimap|virocatch}" >&2
        exit 2
        ;;
esac
TOML="${TOML:-${DEFAULT_TOML}}"

if [[ -z "${TOML}" ]]; then
    echo "ERROR: ViroCatch requires an explicit deployment TOML." >&2
    echo "The repository contains a template only; use the TOML published with the matching model release." >&2
    exit 1
fi
if [[ ! -f "${TOML}" ]]; then
    echo "Configuration does not exist: ${TOML}" >&2
    exit 1
fi
if [[ "${TOML}" == *.template.toml ]] \
    || grep -Fq '<REPLACE_WITH_' "${TOML}"; then
    echo "ERROR: Refusing to run an incomplete ViroCatch configuration template: ${TOML}" >&2
    echo "Use a completed TOML whose thresholds match the exact checkpoint release." >&2
    exit 1
fi
if ! command -v readfish >/dev/null 2>&1; then
    echo "ERROR: Readfish is not installed or is not on PATH." >&2
    echo 'Install the Readfish dependencies with: python -m pip install -e ".[readfish]"' >&2
    exit 1
fi

bash "${REPO_ROOT}/scripts/check_minknow_dorado.sh"

READFISH_OUTPUT="${OUTPUT_ROOT}/readfish_outputs"
mkdir -p "${READFISH_OUTPUT}"

# Readfish resolves mapper inputs relative to its working directory. These
# links retain repository-relative configuration paths while isolating logs.
for path in assets configs .virocatch-assets; do
    if [[ -e "${REPO_ROOT}/${path}" && ! -e "${READFISH_OUTPUT}/${path}" ]]; then
        ln -s "${REPO_ROOT}/${path}" "${READFISH_OUTPUT}/${path}"
    fi
done

echo "Mode: ${MODE}"
echo "Device: ${DEVICE}"
echo "Experiment: ${RUN_NAME}"
echo "TOML: ${TOML}"
echo "Output: ${READFISH_OUTPUT}"
echo "MinKNOW playback or live sequencing must already be running."

cd "${READFISH_OUTPUT}"
readfish targets \
    --device "${DEVICE}" \
    --experiment-name "${RUN_NAME}" \
    --toml "${TOML}" \
    --log-file "${RUN_NAME}_readfish.log"
