#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-}"
DEVICE="${DEVICE:-MS00000}"
RUN_NAME="${RUN_NAME:-playback_test}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/runs/${RUN_NAME}}"
PROFILE="${PROFILE:-deployment}"

case "${PROFILE}" in
    deployment|benchmark-minimap-virocatch-v1)
        ;;
    *)
        echo "Unknown profile: ${PROFILE}" >&2
        echo "Supported profiles: deployment, benchmark-minimap-virocatch-v1" >&2
        exit 2
        ;;
esac

case "${MODE}" in
    minimap)
        if [[ "${PROFILE}" == "benchmark-minimap-virocatch-v1" ]]; then
            DEFAULT_TOML="${REPO_ROOT}/configs/benchmarks/benchmark-minimap-virocatch-v1/minimap_only.toml"
        else
            DEFAULT_TOML="${REPO_ROOT}/configs/readfish_minimap_control.toml"
        fi
        ;;
    virocatch)
        if [[ "${PROFILE}" == "benchmark-minimap-virocatch-v1" ]]; then
            DEFAULT_TOML="${REPO_ROOT}/configs/benchmarks/benchmark-minimap-virocatch-v1/virocatch.toml"
        else
            DEFAULT_TOML="${REPO_ROOT}/configs/readfish_virocatch_hybrid_control.toml"
        fi
        ;;
    *)
        echo "Usage: $0 {minimap|virocatch}" >&2
        exit 2
        ;;
esac
TOML="${TOML:-${DEFAULT_TOML}}"

READFISH_OUTPUT="${OUTPUT_ROOT}/readfish_outputs"
mkdir -p "${READFISH_OUTPUT}"

if [[ ! -f "${TOML}" ]]; then
    echo "Configuration does not exist: ${TOML}" >&2
    exit 1
fi

if [[ "${PROFILE}" == "benchmark-minimap-virocatch-v1" ]] \
    && [[ ! -d "${REPO_ROOT}/.virocatch-assets/benchmark-minimap-virocatch-v1" ]]; then
    echo "Private benchmark bundle is not prepared." >&2
    echo "Run: python scripts/prepare_benchmark_bundle.py /path/to/benchmark-minimap-virocatch-v1" >&2
    exit 1
fi

bash "${REPO_ROOT}/scripts/check_minknow_dorado.sh"

# readfish resolves mapper inputs relative to its working directory. These
# links keep repository-relative configuration paths valid while logs remain
# isolated in the run directory.
for path in assets configs .virocatch-assets; do
    if [[ -e "${REPO_ROOT}/${path}" && ! -e "${READFISH_OUTPUT}/${path}" ]]; then
        ln -s "${REPO_ROOT}/${path}" "${READFISH_OUTPUT}/${path}"
    fi
done

echo "Mode: ${MODE}"
echo "Profile: ${PROFILE}"
echo "Device: ${DEVICE}"
echo "Experiment: ${RUN_NAME}"
echo "TOML: ${TOML}"
echo "Output: ${READFISH_OUTPUT}"
echo "MinKNOW playback must already be running before this command starts."
echo "Wait until the MinKNOW UI reports that the protocol is sequencing."
echo "The readfish readiness timeout applies only after an active protocol is available."

cd "${READFISH_OUTPUT}"
readfish targets \
    --device "${DEVICE}" \
    --experiment-name "${RUN_NAME}" \
    --toml "${TOML}" \
    --log-file "${RUN_NAME}_readfish.log"
