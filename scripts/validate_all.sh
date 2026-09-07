#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

python -m compileall -q analysis scripts src readfish_plugin tests
python analysis/analyze_minimap_playback.py --help >/dev/null
python analysis/analyze_virocatch_playback.py --help >/dev/null
python analysis/compare_playback_outputs.py --help >/dev/null
python analysis/plot_final_aef_wastewater_spikeins.py --help >/dev/null
PYTHONPATH=src python -m unittest discover -s tests -p 'test_*.py'
bash -n scripts/*.sh

release_markers_found=0
while IFS= read -r -d '' file; do
    if [[ -f "${file}" ]] \
        && grep -InEi '(/home/|Documents/|june20[0-9]{2}|(r)(yan)|(j)(aya)|(^|[^[:alnum:]_])((N)(EA)|(T)(EV)|(T)(RV))([^[:alnum:]_]|$)|(t)(est)[ _-]?2(1|2))' "${file}"; then
        release_markers_found=1
    fi
done < <(
    git ls-files -z --cached --others --exclude-standard -- \
        . ':(exclude)scripts/validate_all.sh'
)

if [[ "${release_markers_found}" -ne 0 ]]; then
    echo "Found a machine-specific path, personal marker, or restricted experiment identifier" >&2
    exit 1
fi

echo "Static repository validation passed."
