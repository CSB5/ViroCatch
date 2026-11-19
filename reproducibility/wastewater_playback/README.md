# Wastewater MinKNOW playback and AEF reproduction

This guide covers the complete wastewater MinKNOW playback and absolute
enrichment factor (AEF) workflow for four de-identified conditions.
It compares
minimap2-only adaptive sampling with ViroCatch for Enterovirus and Rhinovirus
spike-ins at `0.01%`, `0.05%`, and `0.1%` after two hours, with the evaluation
genomes either included in or excluded from the online decision assets.

The raw FAST5 and companion experiment bundle are being prepared for release. Until
the placeholders in [`inputs.example.yaml`](inputs.example.yaml) are replaced
with an approved URL, licence, version, and checksums, this public workflow
cannot be executed end to end. Large signal, FASTQ, Readfish, and generated
analysis files remain outside Git.

Historical FASTQ, sequencing summaries and Readfish outputs are not distributed.
Users generate four fresh playback runs from the released FAST5 and analyse
those new outputs. This reproduces the experimental workflow, not necessarily
the exact published numbers: scheduling, basecalling, GPU and software-version
differences can affect individual decisions.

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

Keep the release-controlled run identifiers, sample codes, barcode-to-target
mapping, and spike-in composition in the authorized external data bundle. The
Git repository uses neutral condition labels and an external sample-spec CSV.

The historical targets-in/out bundles are not the final all-human-virus
deployment. Their paired indexes, checkpoints and thresholds must not be
interchanged. Only the wastewater bundle is needed for this guide.

## Hardware and validation status

The experiment used 16 vCPUs on an Intel Xeon Platinum 8259CL, 64 GB RAM and
an NVIDIA Tesla T4 with 16 GB VRAM. See the main
[hardware requirements](../../README.md#hardware-requirements) for the host
baseline, GPU/software compatibility caveats and storage planning.
Four full playbacks require at least eight hours of sequencing time, plus
setup, smoke tests and post-hoc analysis.

The commands and layouts below are reviewed against the prepared bundle and
analysis interfaces. Clean installation and four fresh end-to-end playbacks
of the release remain acceptance tests, not completed validation claims.

## Short 15-minute validation route

To test installation and the complete workflow without repeating eight hours
of playback, run **all four conditions for 15 minutes each** (one hour total,
plus setup and analysis). Before following section 1 in the same Bash shell:

```bash
export PLAYBACK_MINUTES=15
```

Otherwise the guide defaults to 120 minutes per condition. The profile setup
below isolates short runs under `runs/validation_15min/` and analyses under
`runs/validation_15min_analysis/`. Set the duration to **0.25 hours / 15 minutes
in MinKNOW for each short run**; shell variables do not configure MinKNOW.
Keep both full historical analysis groups and the six-sample map unchanged.
Do not combine short/full runs or fill missing conditions with duplicated data.

Follow all sections, including both comparisons and the final plot. The plot
command passes the selected duration so short results are not called two-hour
results. A single condition is only a smoke test: it cannot validate the full
four-condition comparison/figure. On a reused workstation, a new checkout and
new Conda environment avoid some contamination but are not equivalent to a
fresh machine; inventory old data and agree a cleanup scope before deleting it.

For pre-release acceptance, obtain the reviewed test archive, FAST5 and
`SHA256SUMS` privately from the project owner instead of a public Zenodo URL.
Follow the same installation layout/checks below. This private handoff does not
make the data public or establish a distribution licence.

Acceptance means the clean installation, GPU/caller operation, all four analyses,
both comparisons and the correctly labelled plot work. Record actual timings,
software and any manual fixes. It does **not** establish that the manuscript's
two-hour numbers have been independently reproduced. For short runs, inspect
target/total bases and pseudocount flags as well as AEF; sparse controls can
make short-run enrichment unstable. See section 13 for cross-machine checks.
If a selected sample has no usable AEF, inspect its counts and extend/repeat
that condition if needed. Do not replace unavailable values with zeros or
borrow results from a longer run to make the validation figure complete.

## 1. Clone and install ViroCatch

Clone the repository and enter its root directory:

```bash
git clone https://github.com/CSB5/ViroCatch.git
cd ViroCatch
REPO_ROOT="$PWD"
set -euo pipefail
```

Choose the profile (keep these variables in the same Bash shell throughout):

```bash
PLAYBACK_MINUTES="${PLAYBACK_MINUTES:-120}"
RUNS_DIR="$REPO_ROOT/runs"
OUTPUTS_DIR="$REPO_ROOT/runs/manuscript_playback_analysis"
case "$PLAYBACK_MINUTES" in
  15)
    RUNS_DIR="$REPO_ROOT/runs/validation_15min"
    OUTPUTS_DIR="$REPO_ROOT/runs/validation_15min_analysis"
    ;;
  120) ;;
  *) echo "Select PLAYBACK_MINUTES=15 or 120" >&2; exit 1 ;;
esac
printf 'Profile: %s minutes per condition\nRuns: %s\nAnalysis: %s\n' \
  "$PLAYBACK_MINUTES" "$RUNS_DIR" "$OUTPUTS_DIR"
```

Install Conda/Miniforge and a compatible NVIDIA driver first. Create and
activate the provided environment (a specification, not an exact lockfile):

```bash
conda env create -f environment.yml
conda activate virocatch
export PYTHONNOUSERSITE=1
python -m pip install -e ".[readfish,analysis]"
bash scripts/install_readfish_virocatch_patch.sh
python -c "from readfish.plugins.virocatch import Aligner; print('ViroCatch plugin: OK')"
```

Confirm the analysis dependencies and the installed `mappy` interface to
minimap2:

```bash
python -c "import importlib.metadata as md, mappy; print('mappy/minimap2 interface:', md.version('mappy'))"
python -c "import numpy, pandas, matplotlib, seaborn; print('Python analysis packages: OK')"
python analysis/analyze_minimap_playback.py --help >/dev/null
python analysis/analyze_virocatch_playback.py --help >/dev/null
python analysis/compare_playback_outputs.py --help >/dev/null
python analysis/plot_final_aef_wastewater_spikeins.py --help >/dev/null
```

For a strict reproduction, use the versions in `inputs.example.yaml` and
record any hardware or software differences.
Follow the main [installation prerequisites](../../README.md#install),
including its CUDA execution check. MinKNOW, Dorado server and the fast
basecalling model are installed separately through ONT, not by this pip command.
The historical versions are MinKNOW core 6.10.12 and Dorado server/client
7.13.6; the API package version is a separate value and is pinned in
`pyproject.toml`. Post-hoc truth mapping uses the installed `mappy=2.30`
Python binding; it does not invoke a separate `minimap2` command-line binary.

## 2. Obtain and arrange the input data

Obtain the playback-analysis data bundle associated with the manuscript once
it is published. The source FAST5 and companion bundle are being prepared for
release. The project must add the stable download
URL, version, licence, and archive checksum to `inputs.example.yaml` before
claiming that this workflow is publicly executable end to end.

The planned downloads are an assets archive
(`virocatch-wastewater-playback-assets-v1.0.0.tar.gz`) and a separate
`source.fast5`; names are provisional until release. The assets archive
contains this data folder's contents, not a main-deployment `assets/` folder.
After publication, verify both downloads against the published download
checksums, extract the assets under the directory below, and place the signal
file at `playback/source.fast5`. Do not put the wastewater files in the main
deployment's `assets/` directory.

For a private acceptance package, place the three supplied files in
`$HOME/Downloads/virocatch-wastewater-test/`, or set `DOWNLOADS_DIR` to their
actual directory. The same commands apply to the future reviewed downloads.
Use an empty installation destination; do not overwrite an existing dataset:

```bash
DOWNLOADS_DIR="${DOWNLOADS_DIR:-$HOME/Downloads/virocatch-wastewater-test}"
(cd "$DOWNLOADS_DIR" && sha256sum -c SHA256SUMS)
DATA_ROOT="$REPO_ROOT/.virocatch-assets/wastewater-playback-v1"
test ! -e "$DATA_ROOT"
mkdir -p "$DATA_ROOT/playback"
tar -xzf "$DOWNLOADS_DIR/virocatch-wastewater-playback-assets-v1.0.0.tar.gz" \
  -C "$DATA_ROOT"
cp --reflink=auto "$DOWNLOADS_DIR/source.fast5" "$DATA_ROOT/playback/source.fast5"
```

The separate download and installed FAST5 can consume two copies of 36.29 GB
when filesystem cloning is unavailable. Budget additional space for outputs
and caches; do not assume the input size is the total requirement.

Arrange the extracted bundle as follows:

```text
.virocatch-assets/wastewater-playback-v1/
├── README.md
├── LICENSES_AND_ATTRIBUTION.md
├── release_manifest.yaml
├── checksums.sha256
├── playback/source.fast5
├── configs/
│   ├── minimap_targets_in.toml
│   ├── virocatch_targets_in.toml
│   ├── minimap_targets_out.toml
│   └── virocatch_targets_out.toml
├── runtime/
│   ├── targets_in/
│   │   ├── virocatch_index.mmi
│   │   ├── virocatch_model.ckpt
│   │   ├── virocatch_model_runtime.yaml
│   │   └── viral_targets.csv
│   └── targets_out/              # Same four filenames, different paired assets
├── metadata/
│   └── sample_selection.csv
└── references/combined_references.fasta
```

From checkout root, verify the complete installed dataset, including FAST5:

```bash
DATA_ROOT="$REPO_ROOT/.virocatch-assets/wastewater-playback-v1"
(cd "$DATA_ROOT" && sha256sum -c checksums.sha256)
git rev-parse HEAD
python - "$DATA_ROOT/release_manifest.yaml" <<'PY'
import sys
import yaml
with open(sys.argv[1], encoding="utf-8") as handle:
    manifest = yaml.safe_load(handle)
print("Required source commit:", manifest["software"]["commit"])
print("Bundle status:", manifest["status"])
PY
```

If the source commit differs, switch to the manifest's published commit in a
clean checkout before continuing, then reinstall the editable package and
Readfish patch. Do not proceed with failing checksums or incomplete templates.

The focused `sample_selection.csv` is kept with the external bundle and contains
only the mapping needed to select the wastewater samples and label the figure:

```csv
barcode,plot_group,spike_in_level,target_contains
<barcode>,<public plot label>,<percentage without the percent sign>,<text identifying the truth target>
```

Include only the six wastewater spike-ins used in the manuscript figure;
exclude virus-only mixtures. Row order determines plot-group and spike-in-level
order, so list levels as `0.01`, `0.05`, then `0.1` within each virus group.
The target text is checked against both comparison summaries before plotting.
Keep the populated mapping in the external bundle rather than Git.

The source FAST5 contains the full approved experiment, including barcodes
outside the final six-sample figure. The sample mapping selects the plotted
samples; it does not filter the raw signal or limit the full analysis groups.

The original sample spreadsheet is not distributed or required. Playback, AEF
calculation, method comparison, and the final plot use the released files above.
The public plotting command leaves `sample_name` and `spike_in_copies` blank in
its exported CSV; percentages and virus labels come from `sample_selection.csv`.
For local annotation only, the plotting script still accepts optional
`--metadata <spreadsheet.csv>`. Supplying it enables the legacy wastewater checks
and adds original sample names/copy counts to the exported table; it does not
change AEF values, bar heights or figure labels. Do not include those enriched
tables in the public bundle.

## 3. Run the four MinKNOW playbacks

Run all four conditions below before starting analysis. Original run outputs
are not supplied; each analysis consumes the outputs from its own fresh playback.
A new real-time run may differ numerically from the manuscript.

Install and start ONT's MinKNOW/Dorado services and enable a simulated MinION
position. On the historical Linux installation, ONT provides
`/opt/ont/minknow/bin/add_simulated_minion.sh`; use the supported simulator
setup for your installed MinKNOW version if no simulated position exists.
Confirm its device identifier in MinKNOW (the commands below use `MS00000`).
No physical flow cell is required for this playback. Ensure the MinKNOW
service can read the FAST5 and traverse its parent directories. If it needs a
separate copy in its data directory, budget another 36.29 GB.

On the MinKNOW workstation, confirm that Dorado is available and validate all
four released configurations before starting a playback:

```bash
bash scripts/check_minknow_dorado.sh

for condition in \
  minimap_targets_in \
  virocatch_targets_in \
  minimap_targets_out \
  virocatch_targets_out
do
  readfish validate \
    ".virocatch-assets/wastewater-playback-v1/configs/${condition}.toml"
done
```

Confirm from the approved manifest—not from filenames alone—that each TOML
selects the intended method and targets-in or targets-out assets.
The TOMLs use the MinKNOW-managed IPC socket. If your socket differs, update
all four caller addresses consistently and set `DORADO_SOCKET_PATH` for the
preflight helper. Changing that environment variable alone does not change a
TOML. Resolve group membership/permissions using the helper's diagnostics;
do not grant unrestricted access to the socket.

In the MinKNOW UI, select the simulated position, then Start Sequencing.
Set the flow cell and kit, choose the bulk FAST5 in the advanced sequencing
playback/simulation settings, and set the run limit and outputs. Match these
historical settings for every condition (also recorded in the bundle manifest):

| Setting | Value |
| --- | --- |
| Flow cell / sequencing kit | `FLO-MIN114` / `SQK-RPB114-24` |
| Run duration / playback mode | Selected profile: 120 or 15 minutes / `LOOP` |
| Channels / sample rate / read break | 512 / 5000 Hz / 0.8 seconds |
| Basecalling | Enabled; `dna_r10.4.1_e8.2_400bps_fast@v5.2.0` |
| Barcoding kit / split FASTQ by barcode | `SQK-RPB114-24` / enabled |
| Trim barcodes / require both ends | Disabled / disabled |
| Minimum Q score / FASTQ batch duration | 8 / 3600 seconds |
| Sequencing summary / FASTQ pass and fail | Enabled / enabled, gzip compressed |
| POD5 / BAM / new bulk-signal output | Disabled / disabled / disabled |
| Mux scan period / pore reserve / poly(A) estimation | 1.5 hours / disabled / disabled |

MinKNOW UI labels vary by version; verify the saved run report/configuration
against these settings. Do not silently substitute a different caller model,
barcoding setup or built-in adaptive-sampling policy for the released Readfish
configurations. The paired TOMLs define 256 adaptive and 256 control channels.

For the 120-minute profile, first perform a five-minute smoke test per condition. Give these separate
names/output roots such as `runs/smoke_minimap_targets_in/`; never reuse the
full-run directories below. Confirm the summary, barcode-split pass/fail FASTQs,
Readfish TSV, mapper PAF and `channels.toml` are written and the hybrid log
reports CUDA inference. Then start new full-length runs.
For the 15-minute profile, inspect the first few minutes of each validation
run instead; separate five-minute runs are optional. If a run fails, retain its
logs separately and restart into an empty output directory. Do not concatenate
partial runs or reuse old analysis caches.

Before each condition, start a fresh MinKNOW playback for `$PLAYBACK_MINUTES`
minutes (15 or 120, set manually in the UI) from the same
released `source.fast5` on simulated position `MS00000`. Use the basecalling
model recorded in `inputs.example.yaml`, wait until MinKNOW reports
`Sequencing`, and then run the matching command. Do not run conditions
simultaneously or combine failed and successful outputs.

In MinKNOW, set the output directory for each condition to
`$RUNS_DIR/<condition>/playback_outputs` (substitute its condition label).
Enable sequencing-summary and FASTQ output. The commands below create only
the matching `readfish_outputs/`; they do not set MinKNOW's output directory.
Use the resolved absolute path in the UI; it does not expand shell variables.

```bash
# minimap2, targets included
RUN_NAME=minimap_targets_in \
OUTPUT_ROOT="$RUNS_DIR/minimap_targets_in" \
TOML="$PWD/.virocatch-assets/wastewater-playback-v1/configs/minimap_targets_in.toml" \
bash scripts/run_readfish_playback.sh minimap

# ViroCatch, targets included
RUN_NAME=virocatch_targets_in \
OUTPUT_ROOT="$RUNS_DIR/virocatch_targets_in" \
TOML="$PWD/.virocatch-assets/wastewater-playback-v1/configs/virocatch_targets_in.toml" \
bash scripts/run_readfish_playback.sh virocatch

# minimap2, targets excluded
RUN_NAME=minimap_targets_out \
OUTPUT_ROOT="$RUNS_DIR/minimap_targets_out" \
TOML="$PWD/.virocatch-assets/wastewater-playback-v1/configs/minimap_targets_out.toml" \
bash scripts/run_readfish_playback.sh minimap

# ViroCatch, targets excluded
RUN_NAME=virocatch_targets_out \
OUTPUT_ROOT="$RUNS_DIR/virocatch_targets_out" \
TOML="$PWD/.virocatch-assets/wastewater-playback-v1/configs/virocatch_targets_out.toml" \
bash scripts/run_readfish_playback.sh virocatch
```

Run these commands from checkout root, one per fresh MinKNOW run. Do not start
the next condition until the previous protocol and Readfish have stopped.
The helper connects to an already-running protocol; it does not start MinKNOW
or set/stop the run at the selected duration. Set that limit in MinKNOW itself.

For each successful condition, retain the MinKNOW sequencing summary,
`fastq_pass/`, `fastq_fail/`, Readfish TSV and log, mapper PAF, environment
record, repository commit, and the exact configuration and asset checksums.
Keep the `channels.toml` that Readfish writes into the MinKNOW run directory:
it records all adaptive/control channels, including channels absent from the
decision TSV. Record each run's actual sequencing and Readfish start/stop times.
Capture the active environment once per software/hardware configuration:

```bash
bash scripts/capture_environment.sh "$REPO_ROOT/runs/environment_capture"
```

## 4. Select the newly generated outputs

Use the four fresh runs created in section 3 under the selected `$RUNS_DIR`.
Each condition has its own `playback_outputs/` and `readfish_outputs/`
directories. Each playback directory must contain exactly one sequencing summary.
Each Readfish directory must contain exactly one TSV and may also contain its
log and mapper PAF. Keep smoke-test and full-run outputs separate.
Generated analysis outputs are written under the ignored `runs/` directory.

```bash
DATA_ROOT="$REPO_ROOT/.virocatch-assets/wastewater-playback-v1"
# Keep RUNS_DIR and OUTPUTS_DIR selected by the profile in section 1.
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

Check the required inputs before starting:

```bash
test -s "$TRUTH_REFERENCE"
test -s "$SAMPLE_SPEC_CSV"

for condition in minimap_targets_in virocatch_targets_in minimap_targets_out virocatch_targets_out; do
  test -d "$RUNS_DIR/$condition/playback_outputs"
  test -d "$RUNS_DIR/$condition/readfish_outputs"
done
```

Verify the data-bundle checksum against the checksum manifest distributed with
the archive. Do not continue if any required file fails verification.

## 5. Analysis parameters

The four analyses use the same post-hoc settings:

- Truth targets and their barcode groups are supplied externally as
  `--analysis-group` values appropriate to the authorized dataset.
- Adaptive condition recorded by readfish: `virocatch`.
- Minimum post-hoc mapping quality: MAPQ 20.
- Cumulative time-bin width: 60 seconds.
- Control target-base pseudocount: 1.0.
- Provisional pseudocount AEF bins remain in CSV tables but are omitted from plots.

AEF is calculated as:

```text
(adaptive target bases / adaptive total bases)
------------------------------------------------
(control target bases  / control total bases)
```

The commands below use `--rebuild-truth-cache` for a clean reproduction. This
post-hoc mapping step is the slowest part of the workflow. After a successful
run, omit the flag to reuse the compatible cache in the analysis output.

## 6. Analyse minimap2 with targets in the index

```bash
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

## 7. Analyse ViroCatch with targets in the index and model

```bash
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

## 8. Analyse minimap2 with targets outside the index

```bash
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

## 9. Analyse ViroCatch with targets outside the index and model

```bash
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

## 10. Compare methods with targets included

```bash
python analysis/compare_playback_outputs.py \
  --analysis "Minimap-only=$OUTPUTS_DIR/minimap_targets_in" \
  --analysis "ViroCatch=$OUTPUTS_DIR/virocatch_targets_in" \
  --column-title "Minimap-only=Minimap-only AEF — index includes targets" \
  --column-title "ViroCatch=ViroCatch AEF — index + model include targets" \
  --output-dir "$OUTPUTS_DIR/comparisons/targets_in"
```

## 11. Compare methods with targets excluded

```bash
python analysis/compare_playback_outputs.py \
  --analysis "Minimap-only=$OUTPUTS_DIR/minimap_targets_out" \
  --analysis "ViroCatch=$OUTPUTS_DIR/virocatch_targets_out" \
  --column-title "Minimap-only=Minimap-only AEF — index excludes targets" \
  --column-title "ViroCatch=ViroCatch AEF — index + model exclude targets" \
  --output-dir "$OUTPUTS_DIR/comparisons/targets_out"
```

Each comparison writes `comparison_manifest.json` plus CSV, TSV, and Markdown
AEF summaries under its `tables/` directory.
The optional `--metadata-csv` argument is omitted, so original sample-mixture
names are not added to the comparison output.

## 12. Generate the final wastewater spike-in plot

```bash
GENOMES_IN_SUMMARY="$OUTPUTS_DIR/comparisons/targets_in/tables/aef_comparison_summary.csv"
GENOMES_OUT_SUMMARY="$OUTPUTS_DIR/comparisons/targets_out/tables/aef_comparison_summary.csv"
FINAL_AEF_OUTPUT_DIR="$OUTPUTS_DIR/comparisons/final_aef_wastewater_spikeins"

python analysis/plot_final_aef_wastewater_spikeins.py \
  --sample-spec "$SAMPLE_SPEC_CSV" \
  --genomes-in "$GENOMES_IN_SUMMARY" \
  --genomes-out "$GENOMES_OUT_SUMMARY" \
  --output-dir "$FINAL_AEF_OUTPUT_DIR" \
  --duration-minutes "$PLAYBACK_MINUTES" \
  --compact-panel
```

The duration argument labels the supplied **end-of-run summaries**; it does not
truncate a longer run or select its 15-minute bin. Supply the summaries from the
four actual short runs for the short profile. Default 120-minute runs retain
the existing `final_aef_2h_...` filenames and `final_aef_2h` CSV column.
For 15-minute runs the prefix is `final_aef_15min_...`; the CSV uses `final_aef`
and records `duration_minutes=15`. All bars retain two-decimal AEF labels.

The `--compact-panel` option generates a compact `5.63 × 2.89` inch version of
the final wastewater comparison plot with editable SVG text,
Enterovirus/Rhinovirus labels, AEF values printed above every bar to two decimal
places, and the method colors `#1f77b4` for
minimap2 and `#2ca02c` for ViroCatch. It exports the exact plotting data
alongside PNG, SVG, and PDF figures.

## 13. Validate the reproduction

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

if [[ "$PLAYBACK_MINUTES" == 120 ]]; then
  PLOT_DURATION_TAG=2h
else
  PLOT_DURATION_TAG="${PLAYBACK_MINUTES}min"
fi
PLOT_PREFIX="final_aef_${PLOT_DURATION_TAG}_wastewater_spikeins_minimap2_vs_virocatch"

for final_file in \
  "${PLOT_PREFIX}_plot_data.csv" \
  "${PLOT_PREFIX}_compact_panel.png" \
  "${PLOT_PREFIX}_compact_panel.svg" \
  "${PLOT_PREFIX}_compact_panel.pdf"
do
  test -s "$FINAL_AEF_OUTPUT_DIR/$final_file" && echo "OK: $final_file"
done
```

The plotting-data CSV should contain four rows per sample-spec entry: two
target-genome conditions × two methods. Confirm that it contains only the
externally selected barcodes:

```bash
python - "$FINAL_AEF_OUTPUT_DIR/${PLOT_PREFIX}_plot_data.csv" "$SAMPLE_SPEC_CSV" "$PLAYBACK_MINUTES" <<'PY'
import csv
import sys

plot_path, spec_path, duration = sys.argv[1:]
with open(plot_path, newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))
with open(spec_path, newline="", encoding="utf-8-sig") as handle:
    expected = {row["barcode"] for row in csv.DictReader(handle)}

observed = {row["barcode"] for row in rows}
assert len(rows) == len(expected) * 4, f"unexpected row count: {len(rows)}"
assert observed == expected, f"unexpected barcodes: {sorted(observed)}"
assert all(row["sample_name"] == row["spike_in_copies"] == "" for row in rows)
if float(duration) != 120:
    assert all(float(row["duration_minutes"]) == float(duration) for row in rows)
    assert "final_aef_2h" not in rows[0]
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

For private cross-machine validation, copy the **same fresh run outputs**
(sequencing summary, pass/fail FASTQs, `channels.toml`, Readfish TSV/log/PAF)
back to the original workstation and rebuild their analyses without old truth
caches. With matched software/settings, the numerical data should agree apart
from numerical precision; paths, timestamps and image bytes need not match.
Keep these diagnostic outputs private, outside the distributed input bundle.

A comparison with the first 15-minute bin of an independent historical replay
is a separate, approximate biological/operational check. Use the same summary
`start_time` basis and exact `time_bin_min=15`, not each table's last row or the
nearest available bin. The analysis bins reads by start time and counts their
whole sequence lengths; stopping a short run can introduce boundary differences.
Inspect target/total bases, adaptive/control target fractions, actual adaptive
runtime, latency and pseudocount flags before interpreting AEF differences.
Do not impose an arbitrary percentage-agreement threshold on sparse short runs.

Successful short acceptance should be recorded as "fresh-machine four-condition
15-minute workflow validated", not "two-hour manuscript results reproduced".

## Expected final outputs

The tree below shows the default 120-minute profile. For short acceptance,
use `runs/validation_15min_analysis/` and replace `final_aef_2h_` with
`final_aef_15min_` in the four final plotting filenames.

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
        ├── final_aef_2h_wastewater_spikeins_minimap2_vs_virocatch_compact_panel.png
        ├── final_aef_2h_wastewater_spikeins_minimap2_vs_virocatch_compact_panel.svg
        └── final_aef_2h_wastewater_spikeins_minimap2_vs_virocatch_compact_panel.pdf
```

## Troubleshooting

- If multiple sequencing summaries or readfish TSVs are detected, point the
  corresponding directory at a more specific run folder or pass the explicit
  `--sequencing-summary` and `--readfish-tsv` options.
- If cache compatibility fails, rerun the affected individual analysis with
  `--rebuild-truth-cache`.
- If `mappy` cannot be imported, activate the repository environment and
  recreate it from `environment.yml`.
- If comparison inputs are missing, complete both individual analyses and
  inspect their `analysis_manifest.json` files.
- Never substitute the online decision index for the truth reference. The
  truth reference must include every evaluation target in both experimental
  arms.
- Do not publish raw human-derived signal or metadata until the data owner has
  confirmed consent, governance, licensing, and de-identification.
