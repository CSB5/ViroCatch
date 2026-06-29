#!/usr/bin/env bash
set -euo pipefail

# Template only. Edit paths before use.

RUN_NAME="${RUN_NAME:-virocatch_playback_test}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOML="${TOML:-${REPO_ROOT}/configs/readfish_virocatch_hybrid_control.toml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PWD}/${RUN_NAME}}"

cd "${REPO_ROOT}"

mkdir -p "${OUTPUT_ROOT}/readfish_outputs"

echo "Run name: ${RUN_NAME}"
echo "TOML: ${TOML}"
echo "Output root: ${OUTPUT_ROOT}"

echo "Start MinKNOW playback separately, then run readfish targets with your usual MinKNOW connection settings."
echo "Example:"
echo "  readfish targets ${TOML} --log-file ${OUTPUT_ROOT}/readfish_outputs/${RUN_NAME}_readfish.log"
