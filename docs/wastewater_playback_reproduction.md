# Reproducing a 2-hour wastewater playback analysis

This guide describes a corrected adaptive-enrichment-factor (AEF) workflow for
four de-identified playback conditions, two minimap2-versus-ViroCatch
comparisons, and a final wastewater spike-in figure.

The workflow starts from completed MinKNOW playback and readfish output. It
does not rerun MinKNOW playback or readfish. Large signal, FASTQ, readfish, and
generated analysis files are external to this Git repository; see
[`reproducibility_data.md`](reproducibility_data.md).

## Experimental design

| Public condition label | Method | Target-genome condition |
| --- | --- | --- |
| `minimap_targets_in` | minimap2 only | Evaluation targets included in the online index |
| `virocatch_targets_in` | ViroCatch | Evaluation targets included in the online index and model |
| `minimap_targets_out` | minimap2 only | Evaluation targets excluded from the online index |
| `virocatch_targets_out` | ViroCatch | Evaluation targets excluded from the online index and model |

The post-hoc truth reference must include every evaluation target for all four
conditions. Excluding a target from the online decision system must not exclude it
from the truth reference used to calculate enrichment.

Keep the private run identifiers, sample codes, barcode-to-target mapping, and
spike-in composition in the authorized external data bundle. The public
workflow uses neutral condition labels and an external sample-spec CSV.

## 1. Clone and install ViroCatch

Clone the repository and enter its root directory:

```bash
git clone <repository-url> ViroCatch
cd ViroCatch
REPO_ROOT="$PWD"
```

Create and activate the tested Conda environment:

```bash
conda env create -f environment.yml
conda activate virocatch
export PYTHONNOUSERSITE=1
python -m pip install --no-cache-dir --retries 10 --timeout 120 -r requirements-runtime.txt
python -m pip install -e .
```

Confirm the analysis dependencies and minimap2 executable:

```bash
python -c "import numpy, pandas, matplotlib, seaborn; print('Python analysis packages: OK')"
minimap2 --version
python analysis/analyze_minimap_playback.py --help >/dev/null
python analysis/analyze_virocatch_playback.py --help >/dev/null
python analysis/compare_playback_outputs.py --help >/dev/null
python analysis/plot_final_aef_wastewater_spikeins.py --help >/dev/null
```

The environment used for the original analysis is recorded in
[`tested_environment.md`](tested_environment.md).

## 2. Obtain and arrange the input data

Obtain the authorized, de-identified playback-analysis data bundle associated
with the manuscript. Before public release, the project must add the stable
download URL, version, licence, and archive checksum here:

```text
Dataset URL: <dataset-url>
Dataset DOI: <dataset-doi>
Dataset version: <dataset-version>
Archive SHA-256: <sha256>
```

Arrange the extracted bundle as follows. Each `playback_outputs` directory may
be the final MinKNOW run directory or a parent containing exactly one
sequencing summary. Each `readfish_outputs` directory must contain exactly one
readfish TSV and may also contain a readfish log and mapper PAF.

```text
virocatch-playback-data/
├── metadata/
│   ├── wastewater_spikeins.csv
│   └── sample_selection.csv
├── references/
│   └── combined_references.fasta
└── playback_readfish_virocatch_runs/
    ├── minimap_targets_in/
    │   ├── playback_outputs/
    │   └── readfish_outputs/
    ├── virocatch_targets_in/
    │   ├── playback_outputs/
    │   └── readfish_outputs/
    ├── minimap_targets_out/
    │   ├── playback_outputs/
    │   └── readfish_outputs/
    └── virocatch_targets_out/
        ├── playback_outputs/
        └── readfish_outputs/
```

The metadata CSV must retain the columns `Sample name`, `Description`,
`Spike-in amt`, and the sequencing `BC` column. `sample_selection.csv` is kept
with the authorized data and must contain:

```csv
barcode,plot_group,spike_in_level,target_contains
<barcode>,<public plot label>,<display level>,<text identifying the truth target>
```

Do not commit the populated sample-spec file. Its rows encode the private
barcode, target, and spike-in mapping. Recorded copy amounts from the metadata
are preserved only in ignored generated plotting tables.

## 3. Set paths and validate inputs

Set `DATA_ROOT` to the extracted data bundle. Generated outputs are written
under the ignored `runs/` directory by default.

```bash
DATA_ROOT="/path/to/virocatch-playback-data"
RUNS_DIR="$DATA_ROOT/playback_readfish_virocatch_runs"
OUTPUTS_DIR="$REPO_ROOT/runs/manuscript_playback_analysis"
TRUTH_REFERENCE="$DATA_ROOT/references/combined_references.fasta"
METADATA_CSV="$DATA_ROOT/metadata/wastewater_spikeins.csv"
SAMPLE_SPEC_CSV="$DATA_ROOT/metadata/sample_selection.csv"

MINIMAP_SCRIPT="$REPO_ROOT/analysis/analyze_minimap_playback.py"
VIROCATCH_SCRIPT="$REPO_ROOT/analysis/analyze_virocatch_playback.py"
COMPARE_SCRIPT="$REPO_ROOT/analysis/compare_playback_outputs.py"
FINAL_AEF_PLOT_SCRIPT="$REPO_ROOT/analysis/plot_final_aef_wastewater_spikeins.py"

# Populate these from the authorized external experiment manifest.
ANALYSIS_GROUP_1="<truth-target>=<comma-separated-barcodes>"
ANALYSIS_GROUP_2="<truth-target>=<comma-separated-barcodes>"
```

Check the required inputs before starting:

```bash
test -s "$TRUTH_REFERENCE"
test -s "$METADATA_CSV"
test -s "$SAMPLE_SPEC_CSV"

for condition in minimap_targets_in virocatch_targets_in minimap_targets_out virocatch_targets_out; do
  test -d "$RUNS_DIR/$condition/playback_outputs"
  test -d "$RUNS_DIR/$condition/readfish_outputs"
done
```

Verify the data-bundle checksum against the checksum manifest distributed with
the archive. Do not continue if any required file fails verification.

## 4. Analysis parameters

The four analyses use the same post-hoc settings:

- Truth targets and their barcode groups are supplied externally as
  `--analysis-group` values appropriate to the authorized dataset.
- Adaptive condition recorded by readfish: `virocatch`.
- Minimum post-hoc mapping quality: MAPQ 20.
- Cumulative time-bin width: 60 seconds.
- Control target-base pseudocount: 1.0.
- Provisional pseudocount AEF bins remain in CSV tables but are omitted from plots.

Corrected AEF is calculated as:

```text
(adaptive target bases / adaptive total bases)
------------------------------------------------
(control target bases  / control total bases)
```

The commands below use `--rebuild-truth-cache` for a clean reproduction. This
post-hoc mapping step is the slowest part of the workflow. After a successful
run, omit the flag to reuse the compatible cache in the analysis output.

## 5. Analyse minimap2 with targets in the index

```bash
python -u "$MINIMAP_SCRIPT" \
  --playback-dir "$RUNS_DIR/minimap_targets_in/playback_outputs" \
  --readfish-dir "$RUNS_DIR/minimap_targets_in/readfish_outputs" \
  --output-dir "$OUTPUTS_DIR/minimap_targets_in" \
  --truth-reference "$TRUTH_REFERENCE" \
  --analysis-group "$ANALYSIS_GROUP_1" \
  --analysis-group "$ANALYSIS_GROUP_2" \
  --adaptive-condition virocatch \
  --adaptive-label minimap_only \
  --mapq-min 20 \
  --time-bin-seconds 60 \
  --rebuild-truth-cache
```

## 6. Analyse ViroCatch with targets in the index and model

```bash
python -u "$VIROCATCH_SCRIPT" \
  --playback-dir "$RUNS_DIR/virocatch_targets_in/playback_outputs" \
  --readfish-dir "$RUNS_DIR/virocatch_targets_in/readfish_outputs" \
  --output-dir "$OUTPUTS_DIR/virocatch_targets_in" \
  --truth-reference "$TRUTH_REFERENCE" \
  --analysis-group "$ANALYSIS_GROUP_1" \
  --analysis-group "$ANALYSIS_GROUP_2" \
  --adaptive-condition virocatch \
  --adaptive-label virocatch \
  --mapq-min 20 \
  --time-bin-seconds 60 \
  --rebuild-truth-cache
```

## 7. Analyse minimap2 with targets outside the index

```bash
python -u "$MINIMAP_SCRIPT" \
  --playback-dir "$RUNS_DIR/minimap_targets_out/playback_outputs" \
  --readfish-dir "$RUNS_DIR/minimap_targets_out/readfish_outputs" \
  --output-dir "$OUTPUTS_DIR/minimap_targets_out" \
  --truth-reference "$TRUTH_REFERENCE" \
  --analysis-group "$ANALYSIS_GROUP_1" \
  --analysis-group "$ANALYSIS_GROUP_2" \
  --adaptive-condition virocatch \
  --adaptive-label minimap_only \
  --mapq-min 20 \
  --time-bin-seconds 60 \
  --rebuild-truth-cache
```

## 8. Analyse ViroCatch with targets outside the index and model

```bash
python -u "$VIROCATCH_SCRIPT" \
  --playback-dir "$RUNS_DIR/virocatch_targets_out/playback_outputs" \
  --readfish-dir "$RUNS_DIR/virocatch_targets_out/readfish_outputs" \
  --output-dir "$OUTPUTS_DIR/virocatch_targets_out" \
  --truth-reference "$TRUTH_REFERENCE" \
  --analysis-group "$ANALYSIS_GROUP_1" \
  --analysis-group "$ANALYSIS_GROUP_2" \
  --adaptive-condition virocatch \
  --adaptive-label virocatch \
  --mapq-min 20 \
  --time-bin-seconds 60 \
  --rebuild-truth-cache
```

## 9. Compare methods with targets included

```bash
python -u "$COMPARE_SCRIPT" \
  --analysis "Minimap-only=$OUTPUTS_DIR/minimap_targets_in" \
  --analysis "ViroCatch=$OUTPUTS_DIR/virocatch_targets_in" \
  --column-title "Minimap-only=Minimap-only AEF — index includes targets" \
  --column-title "ViroCatch=ViroCatch AEF — index + model include targets" \
  --metadata-csv "$METADATA_CSV" \
  --output-dir "$OUTPUTS_DIR/comparisons/targets_in"
```

## 10. Compare methods with targets excluded

```bash
python -u "$COMPARE_SCRIPT" \
  --analysis "Minimap-only=$OUTPUTS_DIR/minimap_targets_out" \
  --analysis "ViroCatch=$OUTPUTS_DIR/virocatch_targets_out" \
  --column-title "Minimap-only=Minimap-only AEF — index excludes targets" \
  --column-title "ViroCatch=ViroCatch AEF — index + model exclude targets" \
  --metadata-csv "$METADATA_CSV" \
  --output-dir "$OUTPUTS_DIR/comparisons/targets_out"
```

Each comparison writes `comparison_manifest.json` plus CSV, TSV, and Markdown
AEF summaries under its `tables/` directory.

## 11. Generate the final wastewater spike-in figure

```bash
GENOMES_IN_SUMMARY="$OUTPUTS_DIR/comparisons/targets_in/tables/aef_comparison_summary.csv"
GENOMES_OUT_SUMMARY="$OUTPUTS_DIR/comparisons/targets_out/tables/aef_comparison_summary.csv"
FINAL_AEF_OUTPUT_DIR="$OUTPUTS_DIR/comparisons/final_aef_wastewater_spikeins"

python -u "$FINAL_AEF_PLOT_SCRIPT" \
  --metadata "$METADATA_CSV" \
  --sample-spec "$SAMPLE_SPEC_CSV" \
  --genomes-in "$GENOMES_IN_SUMMARY" \
  --genomes-out "$GENOMES_OUT_SUMMARY" \
  --output-dir "$FINAL_AEF_OUTPUT_DIR"
```

The figure uses the manuscript method colors `#1f77b4` for minimap2 and
`#2ca02c` for ViroCatch. It exports the exact plotting data alongside PNG,
SVG, and PDF figures.

## 12. Validate the reproduction

Confirm the four analysis manifests:

```bash
for analysis_name in \
  minimap_targets_in \
  virocatch_targets_in \
  minimap_targets_out \
  virocatch_targets_out
do
  test -s "$OUTPUTS_DIR/$analysis_name/analysis_manifest.json" && \
    echo "OK: $analysis_name"
done
```

Confirm the comparison summaries and final figure files:

```bash
test -s "$GENOMES_IN_SUMMARY" && echo "OK: genomes-in comparison"
test -s "$GENOMES_OUT_SUMMARY" && echo "OK: genomes-out comparison"

for final_file in \
  final_aef_2h_wastewater_spikeins_minimap2_vs_virocatch_plot_data.csv \
  final_aef_2h_wastewater_spikeins_minimap2_vs_virocatch.png \
  final_aef_2h_wastewater_spikeins_minimap2_vs_virocatch.svg \
  final_aef_2h_wastewater_spikeins_minimap2_vs_virocatch.pdf
do
  test -s "$FINAL_AEF_OUTPUT_DIR/$final_file" && echo "OK: $final_file"
done
```

The plotting-data CSV should contain four rows per sample-spec entry: two
target-genome conditions × two methods. Confirm that it contains only the
externally selected barcodes:

```bash
python - "$FINAL_AEF_OUTPUT_DIR/final_aef_2h_wastewater_spikeins_minimap2_vs_virocatch_plot_data.csv" "$SAMPLE_SPEC_CSV" <<'PY'
import csv
import sys

plot_path, spec_path = sys.argv[1:]
with open(plot_path, newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))
with open(spec_path, newline="", encoding="utf-8-sig") as handle:
    expected = {row["barcode"] for row in csv.DictReader(handle)}

observed = {row["barcode"] for row in rows}
assert len(rows) == len(expected) * 4, f"unexpected row count: {len(rows)}"
assert observed == expected, f"unexpected barcodes: {sorted(observed)}"
print("OK: final plotting table contains only externally selected barcodes")
PY
```

For provenance, archive together:

- the repository commit (`git rev-parse HEAD`);
- the data-bundle version and checksum manifest;
- `scripts/capture_environment.sh` output;
- all four `analysis_manifest.json` files;
- both `comparison_manifest.json` files;
- the final plotting-data CSV and vector figure.

## Expected final outputs

```text
runs/manuscript_playback_analysis/
├── minimap_targets_in/
├── virocatch_targets_in/
├── minimap_targets_out/
├── virocatch_targets_out/
└── comparisons/
    ├── targets_in/
    │   ├── comparison_manifest.json
    │   └── tables/aef_comparison_summary.csv
    ├── targets_out/
    │   ├── comparison_manifest.json
    │   └── tables/aef_comparison_summary.csv
    └── final_aef_wastewater_spikeins/
        ├── final_aef_2h_wastewater_spikeins_minimap2_vs_virocatch_plot_data.csv
        ├── final_aef_2h_wastewater_spikeins_minimap2_vs_virocatch.png
        ├── final_aef_2h_wastewater_spikeins_minimap2_vs_virocatch.svg
        └── final_aef_2h_wastewater_spikeins_minimap2_vs_virocatch.pdf
```

## Troubleshooting

- If multiple sequencing summaries or readfish TSVs are detected, point the
  corresponding directory at a more specific run folder or pass the explicit
  `--sequencing-summary` and `--readfish-tsv` options.
- If cache compatibility fails, rerun the affected individual analysis with
  `--rebuild-truth-cache`.
- If `minimap2` is unavailable, activate the repository environment and check
  `which minimap2`.
- If comparison inputs are missing, complete both individual analyses and
  inspect their `analysis_manifest.json` files.
- Never substitute the online decision index for the truth reference. The
  truth reference must include every evaluation target in both experimental
  arms.
- Do not publish raw human-derived signal or metadata until the data owner has
  confirmed consent, governance, licensing, and de-identification.
