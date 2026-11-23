# Wastewater playback and enrichment analysis

This optional workflow compares minimap2-only adaptive sampling with ViroCatch
for Enterovirus and Rhinovirus spike-ins at 0.01%, 0.05% and 0.1%, with their
genomes included in or excluded from the online index/model.

**Data download: pending release.** The separate wastewater bundle and source
FAST5 must be available before this workflow can be run end to end. Download
locations and versions will be listed in [inputs.example.yaml](inputs.example.yaml).
The final deployment bundle is not used here.

## 1. Install

Follow the main [Install section](../../README.md#install), then run the
following from checkout root in the same Bash shell:

```bash
conda activate virocatch
export PYTHONNOUSERSITE=1
python -m pip install -e ".[analysis]"
REPO_ROOT="$PWD"
RUNS_DIR="$REPO_ROOT/runs/wastewater_playback_runs"
OUTPUTS_DIR="$REPO_ROOT/runs/wastewater_playback_analysis"
set -euo pipefail
```

See [hardware requirements](../../README.md#hardware-requirements). The historical run used
MinKNOW core 6.10.12, Dorado server/client 7.13.6 and Readfish 2024.3.0.
Use the software versions and source revision recorded in the bundle manifest.
Allow space for the 36.29 GB FAST5, installed assets, four runs and analysis
caches. Source-code installation does not install MinKNOW/Dorado.

## 2. Install the wastewater data

Download the wastewater assets archive, `source.fast5` and `SHA256SUMS`.
Set `DOWNLOADS_DIR` to their directory and install into an empty destination:

```bash
DOWNLOADS_DIR="$HOME/Downloads/virocatch-wastewater"
(cd "$DOWNLOADS_DIR" && sha256sum -c SHA256SUMS)
DATA_ROOT="$REPO_ROOT/.virocatch-assets/wastewater-playback-v1"
test ! -e "$DATA_ROOT"
mkdir -p "$DATA_ROOT/playback"
tar -xzf "$DOWNLOADS_DIR/virocatch-wastewater-playback-assets-v1.0.0.tar.gz" \
  -C "$DATA_ROOT"
mv -n "$DOWNLOADS_DIR/source.fast5" "$DATA_ROOT/playback/source.fast5"
(cd "$DATA_ROOT" && sha256sum -c checksums.sha256)
```

The installed layout is:

```text
.virocatch-assets/wastewater-playback-v1/
├── configs/                         # Four condition-specific Readfish TOMLs
├── runtime/
│   ├── targets_in/                  # Index, checkpoint, runtime YAML, targets
│   └── targets_out/                 # Separate matched index/model assets
├── playback/source.fast5
├── references/combined_references.fasta
├── metadata/sample_selection.csv
├── release_manifest.yaml
└── checksums.sha256
```

Keep each historical model/index/threshold set together. Use the source commit
in the manifest; reinstall the package and Readfish patch if you switch revisions.

The FAST5 contains the full experiment. `sample_selection.csv` selects the six
wastewater samples for the figure; it does not filter raw signal. No original
sample spreadsheet or historical run outputs are required.

## 3. Run four independent two-hour playbacks

Complete steps 3.1–3.4 from checkout root, in the same Bash shell with the
`virocatch` environment active. Do not start a playback until every check passes.

### 3.1. Check MinKNOW and Dorado

```bash
if ! bash scripts/check_minknow_dorado.sh; then
  echo "Stop here: resolve the reported errors, then rerun this check."
fi
```

If it reports a Dorado socket-access permission error, run the scoped fix and
repeat the check:

```bash
bash scripts/check_minknow_dorado.sh --fix-permissions
bash scripts/check_minknow_dorado.sh
```

For other errors, follow the helper's diagnostics first. Missing group membership
requires logging out and back in after adding the user to the `minknow` group;
inactive services must be restored before continuing. If the socket differs,
update all four TOML caller addresses and set `DORADO_SOCKET_PATH` for the helper.
Proceed only after it prints `MinKNOW/Dorado preflight passed`.

### 3.2. Validate all four Readfish configurations

```bash
for condition in minimap_targets_in virocatch_targets_in minimap_targets_out virocatch_targets_out; do
  readfish validate "$DATA_ROOT/configs/$condition.toml"
done
```

All four must load their caller and aligner successfully. The TOMLs assign
256 adaptive and 256 control channels. Keep the historical model/index/threshold
pairs unchanged, and use the full truth reference for analysis of every condition,
including when the online targets are excluded.

### 3.3. Create writable MinKNOW output folders

The Linux commands below assume the MinKNOW service runs as user/group
`minknow` and require sudo. Confirm the service account first:

```bash
systemctl show minknow.service -p User -p Group
```

If it reports a different user/group, substitute those in the commands below.
Create a separate output folder for each run, grant the service group access
only to those folders, and check access as the service user:

```bash
for condition in minimap_targets_in virocatch_targets_in minimap_targets_out virocatch_targets_out; do
  PLAYBACK_OUTPUT="$RUNS_DIR/$condition/playback_outputs"
  mkdir -p "$PLAYBACK_OUTPUT"
  sudo chgrp minknow "$PLAYBACK_OUTPUT"
  sudo chmod 2775 "$PLAYBACK_OUTPUT"
  sudo -u minknow test -r "$PLAYBACK_OUTPUT"
  sudo -u minknow test -w "$PLAYBACK_OUTPUT"
  sudo -u minknow test -x "$PLAYBACK_OUTPUT"
  printf '%s output: %s\n' "$condition" "$PLAYBACK_OUTPUT"
done
```

Save the printed absolute paths for the MinKNOW file-location fields. If any
access check fails, stop and check parent-directory traversal permissions;
do not make the whole checkout world-writable.

### 3.4. Make the bundle FAST5 visible and check read access

Use the **verified `source.fast5` installed in section 2**, at
`$DATA_ROOT/playback/source.fast5`. Its `.virocatch-assets` parent is hidden,
so expose the same file through a visible hardlink for the MinKNOW file browser:

```bash
PLAYBACK_FAST5="$REPO_ROOT/playback_input/source.fast5"
mkdir -p "$REPO_ROOT/playback_input"
ln "$DATA_ROOT/playback/source.fast5" "$PLAYBACK_FAST5"
sudo -u minknow test -r "$PLAYBACK_FAST5"
printf 'Simulated playback FAST5: %s\n' "$PLAYBACK_FAST5"
```

The hardlink uses no additional FAST5 data space. Do not modify either path.
If the destination already exists, stop and verify it rather than overwriting it.
If the read-access check fails, inspect the path with `namei -l "$PLAYBACK_FAST5"`
and grant the service traversal/read access only where required. Do not continue
until MinKNOW can read the file.

### 3.5. Configure each run in the MinKNOW UI

Only continue once Dorado preflight, all four config validations, all output-folder
access checks and the FAST5 read-access check have passed.

Use the simulated MinION position `MS00000`. If none exists, use ONT's simulator
setup (the Linux installation provides `/opt/ont/minknow/bin/add_simulated_minion.sh`),
then repeat the preflight checks. The simulator/playback configuration must use
512 channels, a 5000 Hz sample rate, a 0.8-second read break and `LOOP` playback.

Select the simulated position and **Start Sequencing**. Configure **one condition
at a time**, in the following UI order.

**Experiment name and sample ID**

For each new run, enter both identifiers exactly as shown, and use its matching
output folder later in the setup:

| Experiment name | Sample ID | MinKNOW file location |
| --- | --- | --- |
| `minimap_targets_in` | `minimap_targets_in` | `$RUNS_DIR/minimap_targets_in/playback_outputs` |
| `virocatch_targets_in` | `virocatch_targets_in` | `$RUNS_DIR/virocatch_targets_in/playback_outputs` |
| `minimap_targets_out` | `minimap_targets_out` | `$RUNS_DIR/minimap_targets_out/playback_outputs` |
| `virocatch_targets_out` | `virocatch_targets_out` | `$RUNS_DIR/virocatch_targets_out/playback_outputs` |

The `minimap_*` runs use minimap2 only; `virocatch_*` runs use ViroCatch.
`targets_in` includes the spike-in genomes in the online index/model;
`targets_out` excludes them. In the UI, paste the **absolute paths printed above**:
MinKNOW does not expand `$RUNS_DIR`, `$REPO_ROOT` or `$PLAYBACK_FAST5`.

**Flow cell and sequencing kit**

| Setting | Selection |
| --- | --- |
| Flow cell type | `FLO-MIN114` |
| Sequencing kit | Rapid PCR Barcoding Kit (`SQK-RPB114-24`) |

**Final settings page**

| Section | Setting | Selection |
| --- | --- | --- |
| Basecalling | Basecalling | **On** |
| Basecalling | Model | **Fast – v5.2.0 – 400bps** (`dna_r10.4.1_e8.2_400bps_fast@v5.2.0`) |
| Basecalling | Modified bases | Off |
| Barcoding | Barcoding | **On**; kit `SQK-RPB114-24` |
| Barcoding | Trim | Off |
| Barcoding | Barcode both ends | Off |
| Barcoding | Selected barcodes | All |
| Alignment | Alignment | Off |
| Adaptive sampling | MinKNOW adaptive sampling | **Off**; Readfish controls adaptive sampling separately |
| Advanced sequencing options | Simulated playback | Paste the absolute **Simulated playback FAST5** path printed in step 3.4 |
| Advanced sequencing options | Playback mode | `LOOP` |
| Advanced sequencing options | Mux scan period | 1.5 hours |
| Advanced sequencing options | Pore reserve | Off |
| Advanced sequencing options | Poly(A) estimation | Off |
| Data targets → Conditions | Run limit | Stop run when sequencing reaches **2 hours** |
| Output → File output options | File location | Paste the absolute output path for the current condition from step 3.3 |
| Output | Data format | FASTQ |
| Output | Output frequency | Hourly (3600 seconds) |
| Output | FASTQ compression | On |
| Output | Barcode splitting | On |
| Output | Raw reads | Off (no POD5/FAST5 output) |
| Output | BAM / new bulk-signal output | Off / off |
| Output | Sequencing summary / FASTQ pass and fail | Enabled / retain both |
| Filtering | Min Q score | **8** |

Before starting each run, verify **Fast**, not HAC, and **Min Q score 8**, not 9.
These settings determine the FASTQs used for post-hoc truth mapping; the Readfish
TOML does not set MinKNOW's FASTQ basecalling model.

### 3.6. Start the matching Readfish command

Start the configured two-hour MinKNOW playback. Wait for **Sequencing**, then
promptly run **only the command for that condition** below from checkout root
with the `virocatch` environment active. Start a new MinKNOW run for each condition.

```bash
# minimap2, targets included
RUN_NAME=minimap_targets_in \
OUTPUT_ROOT="$RUNS_DIR/minimap_targets_in" \
TOML="$DATA_ROOT/configs/minimap_targets_in.toml" \
bash scripts/run_readfish_playback.sh minimap
```

```bash
# ViroCatch, targets included
RUN_NAME=virocatch_targets_in \
OUTPUT_ROOT="$RUNS_DIR/virocatch_targets_in" \
TOML="$DATA_ROOT/configs/virocatch_targets_in.toml" \
bash scripts/run_readfish_playback.sh virocatch
```

```bash
# minimap2, targets excluded
RUN_NAME=minimap_targets_out \
OUTPUT_ROOT="$RUNS_DIR/minimap_targets_out" \
TOML="$DATA_ROOT/configs/minimap_targets_out.toml" \
bash scripts/run_readfish_playback.sh minimap
```

```bash
# ViroCatch, targets excluded
RUN_NAME=virocatch_targets_out \
OUTPUT_ROOT="$RUNS_DIR/virocatch_targets_out" \
TOML="$DATA_ROOT/configs/virocatch_targets_out.toml" \
bash scripts/run_readfish_playback.sh virocatch
```

Do not run conditions simultaneously or reuse failed-run directories. The helper writes only
`readfish_outputs/`; it neither starts MinKNOW nor sets its duration/output.
Retain the sequencing summary, pass/fail FASTQs, Readfish TSV/log/PAF and the
`channels.toml` written inside the MinKNOW run directory.

## 4. Analyse the four runs

Load both complete target/barcode groups from the manifest; the six-sample
plotting map is not a substitute for these analysis groups:

```bash
TRUTH_REFERENCE="$DATA_ROOT/references/combined_references.fasta"
SAMPLE_SPEC_CSV="$DATA_ROOT/metadata/sample_selection.csv"

# Read the complete historical groups; do not infer them from the six-row plot map.
ANALYSIS_GROUPS_TEXT="$(python - "$DATA_ROOT/release_manifest.yaml" <<'PY'
import sys
import yaml
with open(sys.argv[1], encoding="utf-8") as handle:
    groups = yaml.safe_load(handle)["analysis_groups"]
assert len(groups) == 2, "Expected two released analysis groups"
for group in groups:
    assert group["target_species"] and group["barcodes"]
    print(group["target_species"] + "=" + ",".join(group["barcodes"]))
PY
)"
mapfile -t ANALYSIS_GROUPS <<< "$ANALYSIS_GROUPS_TEXT"
ANALYSIS_GROUP_1="${ANALYSIS_GROUPS[0]}"
ANALYSIS_GROUP_2="${ANALYSIS_GROUPS[1]}"
```

Display the loaded analysis groups:

```bash
printf '%s\n' "$ANALYSIS_GROUP_1" "$ANALYSIS_GROUP_2"
```

Expected output:

```text
Enterovirus_68__contig001=barcode10,barcode11,barcode12,barcode13,barcode14,barcode15
Rhinovirus_89__contig001=barcode16,barcode17,barcode18,barcode19,barcode20,barcode21
```

Run these analyses after all playbacks finish. Each playback directory must
contain one sequencing summary and each Readfish directory one decision TSV.
The commands rebuild truth mapping with `mappy`, MAPQ 20, 60-second bins and
a control-target pseudocount of 1.0. Pseudocount bins remain in tables but are
omitted from time-course plots. The adaptive condition is `virocatch` for both
methods; their output labels differ.

```bash
# minimap2, targets included
python analysis/analyze_minimap_playback.py \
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
  --control-target-pseudocount 1.0 \
  --rebuild-truth-cache
```

```bash
# ViroCatch, targets included
python analysis/analyze_virocatch_playback.py \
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
  --control-target-pseudocount 1.0 \
  --rebuild-truth-cache
```

```bash
# minimap2, targets excluded
python analysis/analyze_minimap_playback.py \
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
  --control-target-pseudocount 1.0 \
  --rebuild-truth-cache
```

```bash
# ViroCatch, targets excluded
python analysis/analyze_virocatch_playback.py \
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
  --control-target-pseudocount 1.0 \
  --rebuild-truth-cache
```

## 5. Compare minimap2 and ViroCatch

```bash
# Targets included
python analysis/compare_playback_outputs.py \
  --analysis "Minimap-only=$OUTPUTS_DIR/minimap_targets_in" \
  --analysis "ViroCatch=$OUTPUTS_DIR/virocatch_targets_in" \
  --column-title "Minimap-only=Minimap-only AEF — index includes targets" \
  --column-title "ViroCatch=ViroCatch AEF — index + model include targets" \
  --output-dir "$OUTPUTS_DIR/comparisons/targets_in"
```

```bash
# Targets excluded
python analysis/compare_playback_outputs.py \
  --analysis "Minimap-only=$OUTPUTS_DIR/minimap_targets_out" \
  --analysis "ViroCatch=$OUTPUTS_DIR/virocatch_targets_out" \
  --column-title "Minimap-only=Minimap-only AEF — index excludes targets" \
  --column-title "ViroCatch=ViroCatch AEF — index + model exclude targets" \
  --output-dir "$OUTPUTS_DIR/comparisons/targets_out"
```

## 6. Generate the manuscript-style figure

```bash
GENOMES_IN_SUMMARY="$OUTPUTS_DIR/comparisons/targets_in/tables/aef_comparison_summary.csv"
GENOMES_OUT_SUMMARY="$OUTPUTS_DIR/comparisons/targets_out/tables/aef_comparison_summary.csv"
FINAL_AEF_OUTPUT_DIR="$OUTPUTS_DIR/comparisons/final_aef_wastewater_spikeins"

python analysis/plot_final_aef_wastewater_spikeins.py \
  --sample-spec "$SAMPLE_SPEC_CSV" \
  --genomes-in "$GENOMES_IN_SUMMARY" \
  --genomes-out "$GENOMES_OUT_SUMMARY" \
  --output-dir "$FINAL_AEF_OUTPUT_DIR" \
  --duration-minutes 120 \
  --compact-panel
```

This writes PNG, SVG and PDF figures with two-decimal AEF values above the
bars, plus `final_aef_2h_wastewater_spikeins_minimap2_vs_virocatch_plot_data.csv`
containing 24 rows (six samples × two methods × two target contexts).
No sample spreadsheet argument is needed.

By default, unavailable AEF values stop plotting. To display incomplete results,
add `--allow-missing-aef`: missing estimates appear as `N/A` without bars, and
the plot-data CSV retains blank values with an `aef_status` column. Genuine
zero AEF remains `0.00`; this option does not change analysis or pseudocount filtering.

Each individual analysis and comparison also writes a JSON manifest. Retain
these, the input checksums and an environment record:

```bash
bash scripts/capture_environment.sh "$OUTPUTS_DIR/environment" \
  "$DATA_ROOT/checksums.sha256"
```

AEF is the adaptive target-base fraction divided by the control target-base
fraction. Fresh real-time runs can differ from the reported numbers because
of hardware, software and decision timing. Inspect read counts and pseudocount
flags when interpreting sparse samples; do not replace missing AEF with zero.
