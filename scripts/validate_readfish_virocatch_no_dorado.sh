#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOML="${1:-${REPO_ROOT}/configs/readfish_virocatch_hybrid_control_no_dorado.toml}"

cd "${REPO_ROOT}"

READFISH_BIN="${CONDA_PREFIX:-}/bin/readfish"
if [[ ! -x "${READFISH_BIN}" ]]; then
    READFISH_BIN="$(command -v readfish)"
fi

echo "Validating without Dorado: ${TOML}"
echo "Using readfish: ${READFISH_BIN}"
python -c "from readfish.plugins.virocatch import Aligner; print('virocatch plugin ok')"
python -c "from viral_poc.ml_ani_benchmark import AniBinaryLightningModule; from viral_poc.ml_features import tensorize_batch; print('viral_poc ok')"
"${READFISH_BIN}" validate "${TOML}"
