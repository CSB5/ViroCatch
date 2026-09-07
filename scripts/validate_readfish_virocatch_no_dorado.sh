#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEMPLATE="${REPO_ROOT}/configs/readfish_virocatch_hybrid_control_no_dorado.template.toml"

if [[ "$#" -ne 1 ]]; then
    echo "Usage: $0 <completed-virocatch-no-dorado.toml>" >&2
    echo "The repository contains a non-runnable template at: ${TEMPLATE}" >&2
    exit 2
fi
TOML="$1"

cd "${REPO_ROOT}"

READFISH_BIN="${CONDA_PREFIX:-}/bin/readfish"
if [[ ! -x "${READFISH_BIN}" ]]; then
    if ! READFISH_BIN="$(command -v readfish)"; then
        echo "ERROR: Readfish is not installed or is not on PATH." >&2
        echo 'Install the Readfish dependencies with: python -m pip install -e ".[readfish]"' >&2
        exit 1
    fi
fi
if [[ ! -f "${TOML}" ]]; then
    echo "ERROR: Readfish configuration does not exist: ${TOML}" >&2
    exit 1
fi
if [[ "${TOML}" == *.template.toml ]] \
    || grep -Fq '<REPLACE_WITH_' "${TOML}"; then
    echo "ERROR: Refusing to validate an incomplete configuration template: ${TOML}" >&2
    echo "Use a completed TOML whose thresholds match the exact checkpoint release." >&2
    exit 1
fi

echo "Validating without Dorado: ${TOML}"
echo "Using readfish: ${READFISH_BIN}"
if ! python -c "from readfish.plugins.virocatch import Aligner" >/dev/null 2>&1; then
    echo "ERROR: The ViroCatch Readfish plugin cannot be imported." >&2
    echo "Run: bash scripts/install_readfish_virocatch_patch.sh" >&2
    exit 1
fi
echo "virocatch plugin ok"
if ! python -c "from viral_poc.ml_ani_benchmark import AniBinaryLightningModule; from viral_poc.ml_features import tensorize_batch" >/dev/null 2>&1; then
    echo "ERROR: The viral_poc runtime cannot be imported in the active Python environment." >&2
    echo 'Install the repository with: python -m pip install -e ".[readfish]"' >&2
    exit 1
fi
echo "viral_poc ok"
"${READFISH_BIN}" validate "${TOML}"
