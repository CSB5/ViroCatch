#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOML="${1:-${REPO_ROOT}/configs/readfish_virocatch_hybrid_control.toml}"

cd "${REPO_ROOT}"

echo "Validating: ${TOML}"
python -c "from readfish.plugins.virocatch import Aligner; print('virocatch plugin ok')"
python -c "from viral_poc.ml_ani_benchmark import AniBinaryLightningModule; from viral_poc.ml_features import tensorize_batch; print('viral_poc ok')"
readfish validate "${TOML}"
