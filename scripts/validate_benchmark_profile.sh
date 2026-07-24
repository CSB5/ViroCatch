#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE_ROOT="${REPO_ROOT}/.virocatch-assets/benchmark-test21-test22-v1"
TEST21_TOML="${REPO_ROOT}/configs/benchmarks/benchmark-test21-test22-v1/test21_minimap.toml"
TEST22_TOML="${REPO_ROOT}/configs/benchmarks/benchmark-test21-test22-v1/test22_virocatch.toml"
TEST22_TRAINING_CONFIG="${REPO_ROOT}/configs/benchmarks/benchmark-test21-test22-v1/test22_model_training.yaml"
TEST22_RUNTIME_CONFIG="${REPO_ROOT}/configs/benchmarks/benchmark-test21-test22-v1/test22_model_runtime.yaml"

if [[ -z "${CONDA_PREFIX:-}" ]]; then
    echo "ERROR: Activate the ViroCatch conda environment first." >&2
    exit 1
fi

if [[ ! -d "${PROFILE_ROOT}" ]]; then
    echo "ERROR: Private benchmark bundle is not prepared." >&2
    echo "Run: python scripts/prepare_benchmark_bundle.py /path/to/benchmark-test21-test22-v1" >&2
    exit 1
fi

cd "${REPO_ROOT}"

runtime_check_dir="$(mktemp -d)"
cleanup() {
    rm -r -- "${runtime_check_dir}"
}
trap cleanup EXIT

python scripts/build_runtime_model_config.py \
    --training-config "${TEST22_TRAINING_CONFIG}" \
    --checkpoint "${PROFILE_ROOT}/runtime/viral_model.ckpt" \
    --output "${runtime_check_dir}/test22_model_runtime.yaml"
if ! diff -u \
    "${TEST22_RUNTIME_CONFIG}" \
    "${runtime_check_dir}/test22_model_runtime.yaml"; then
    echo "ERROR: Committed Test 22 runtime config is not reproducible." >&2
    echo "Regenerate it with scripts/build_runtime_model_config.py." >&2
    exit 1
fi
echo "Test 22 runtime model configuration is checkpoint-derived and reproducible."

bash scripts/install_readfish_virocatch_patch.sh
bash scripts/check_minknow_dorado.sh
readfish validate "${TEST21_TOML}"
readfish validate "${TEST22_TOML}"

echo "Private Test 21/22 benchmark validation passed."
