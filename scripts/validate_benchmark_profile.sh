#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE_ROOT="${REPO_ROOT}/.virocatch-assets/benchmark-minimap-virocatch-v1"
MINIMAP_TOML="${REPO_ROOT}/configs/benchmarks/benchmark-minimap-virocatch-v1/minimap_only.toml"
VIROCATCH_TOML="${REPO_ROOT}/configs/benchmarks/benchmark-minimap-virocatch-v1/virocatch.toml"
VIROCATCH_TRAINING_CONFIG="${REPO_ROOT}/configs/benchmarks/benchmark-minimap-virocatch-v1/virocatch_model_training.yaml"
VIROCATCH_RUNTIME_CONFIG="${REPO_ROOT}/configs/benchmarks/benchmark-minimap-virocatch-v1/virocatch_model_runtime.yaml"

if [[ -z "${CONDA_PREFIX:-}" ]]; then
    echo "ERROR: Activate the ViroCatch conda environment first." >&2
    exit 1
fi

if [[ ! -d "${PROFILE_ROOT}" ]]; then
    echo "ERROR: Private benchmark bundle is not prepared." >&2
    echo "Run: python scripts/prepare_benchmark_bundle.py /path/to/benchmark-minimap-virocatch-v1" >&2
    exit 1
fi

cd "${REPO_ROOT}"

runtime_check_dir="$(mktemp -d)"
cleanup() {
    rm -r -- "${runtime_check_dir}"
}
trap cleanup EXIT

python scripts/build_runtime_model_config.py \
    --training-config "${VIROCATCH_TRAINING_CONFIG}" \
    --checkpoint "${PROFILE_ROOT}/runtime/viral_model.ckpt" \
    --output "${runtime_check_dir}/virocatch_model_runtime.yaml"
if ! diff -u \
    "${VIROCATCH_RUNTIME_CONFIG}" \
    "${runtime_check_dir}/virocatch_model_runtime.yaml"; then
    echo "ERROR: Committed ViroCatch runtime config is not reproducible." >&2
    echo "Regenerate it with scripts/build_runtime_model_config.py." >&2
    exit 1
fi
echo "ViroCatch runtime model configuration is checkpoint-derived and reproducible."

bash scripts/install_readfish_virocatch_patch.sh
bash scripts/check_minknow_dorado.sh
readfish validate "${MINIMAP_TOML}"
readfish validate "${VIROCATCH_TOML}"

echo "Private minimap-only versus ViroCatch benchmark validation passed."
