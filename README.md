# ViroCatch

ViroCatch is a hybrid viral nanopore adaptive sampling classifier for detecting
and enriching human-infecting viruses. It uses minimap2 first and applies a
convolutional neural-network fallback when a read does not pass the minimap2
decision rule.

> Research software: validate every configuration with MinKNOW playback before
> using it in a live sequencing experiment.

The accompanying manuscript is in preparation. A permanent manuscript link
will be added after publication.

## Hardware requirements

The wastewater playback experiment used an Intel Xeon Platinum 8259CL
(16 vCPUs), 64 GB RAM and an NVIDIA Tesla T4 with 16 GB VRAM.

For real-time deployment, we expect a Linux/NVIDIA host meeting or exceeding
[ONT's MinION Mk1D host specifications](https://nanoporetech.com/document/requirements/minion-mk1d-device-and-it-specifications):
six CPU cores (Intel i5 / AMD or better), 16 GB RAM, an NVIDIA RTX 5060 Laptop
GPU or better, and a 1 TB SSD. This is an expected baseline, not a measured
ViroCatch minimum; validate throughput with your chosen basecalling model.

Use compatible NVIDIA drivers and PyTorch/CUDA builds. The supplied CUDA 12.1
environment needs updating for RTX 50-series GPUs; see the
[PyTorch installation guidance](https://pytorch.org/get-started/locally/).
Wastewater reproduction also needs space for the 36.29 GB FAST5, four runs
and analysis caches.

## Install

The Python package is tested on Python 3.10–3.12. MinKNOW deployment is
supported on Linux, and the experiment-tested environment uses Python 3.10,
Readfish 2024.3.0, and a MinKNOW-managed Dorado basecall server. A CUDA-capable
GPU is expected for real-time use with the released configurations. CPU-only
checks do not establish real-time performance.

Install Conda/Miniforge and the supported NVIDIA driver first. Separately
install MinKNOW, its managed Dorado server and the required basecalling model
using ONT's distribution; pip does not install them. The historical playback
used MinKNOW core 6.10.12 and Dorado server/client 7.13.6. Newer ONT versions
require a compatible client and renewed playback validation.

```bash
git clone https://github.com/CSB5/ViroCatch.git
cd ViroCatch
conda env create -f environment.yml
conda activate virocatch
export PYTHONNOUSERSITE=1
python -m pip install -e ".[readfish]"
bash scripts/install_readfish_virocatch_patch.sh
```

A source checkout is currently required because the Readfish patch,
configuration files, and run helpers are not installed by the Python wheel.

`environment.yml` installs `mappy=2.30` from Bioconda because its PyPI source
distribution may fail in pip's isolated build environment. MinKNOW and Dorado
are installed separately by Oxford Nanopore Technologies.
The environment file is a starting specification, not an exact dependency
lockfile. Confirm the active executables and GPU before real-time testing:

```bash
command -v python
command -v readfish
python -c "import importlib.metadata as m; print('Readfish:', m.version('readfish'))"
python -c "from readfish.plugins.virocatch import Aligner; print('ViroCatch plugin: OK')"
python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA is unavailable; check the driver/PyTorch build"
x = torch.ones((16, 16), device="cuda")
_ = x @ x
torch.cuda.synchronize()
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
PY
bash scripts/validate_all.sh
```

The GPU check intentionally fails on a CPU-only machine. Use that machine only
for static checks or post-hoc analysis, not as evidence of playback readiness.

## Add the matched deployment release

The deployment files are versioned external assets rather than Git objects.
Their public download location will be added before release. A deployment
release must provide one matched set containing:

- the model checkpoint and its runtime YAML;
- the minimap2 index and target list;
- completed Readfish TOMLs with thresholds calibrated for that checkpoint;
- SHA-256 checksums and a release identifier.

**Zenodo download: pending release.** Once available, download
`virocatch-deployment-v1.0.0.tar.gz` and its `SHA256SUMS` into the same directory.
Set `DOWNLOADS_DIR` to that directory. From a fresh ViroCatch checkout root,
run the following, stopping if any command fails. Do not extract over an
existing deployment:

```bash
set -euo pipefail
REPO_ROOT="$PWD"
DOWNLOADS_DIR="$HOME/Downloads/virocatch-deployment"
(cd "$DOWNLOADS_DIR" && sha256sum -c SHA256SUMS)
test ! -e "$REPO_ROOT/assets/release_manifest.yaml"
tar -xzf "$DOWNLOADS_DIR/virocatch-deployment-v1.0.0.tar.gz" \
  -C "$REPO_ROOT"
(cd "$REPO_ROOT/assets" && sha256sum -c checksums.sha256)
```

Both checksum checks must pass before continuing. The archive adds completed
deployment `.toml` files; the repository's `.template.toml` files remain unchanged.
The installed layout is:

```text
assets/
├── checksums.sha256
├── release_manifest.yaml
├── README.md
├── LICENSES_AND_ATTRIBUTION.md
├── indexes/virocatch_index.mmi
├── metadata/
│   ├── included_genomes.csv
│   └── cnn_thresholds.csv
├── models/
│   ├── virocatch_model.ckpt
│   └── virocatch_model_runtime.yaml
└── targets/viral_targets.csv
configs/
├── readfish_virocatch_hybrid_control.toml
└── readfish_virocatch_hybrid_control_no_dorado.toml
```

The repository contains clearly labelled templates, not runnable ViroCatch
deployment TOMLs. Never carry threshold values from one checkpoint to another.
See [`assets/README.md`](assets/README.md) for the current release status.
Extract the deployment archive at checkout root so `assets/` and `configs/`
are siblings. Use the source commit specified by its `release_manifest.yaml`.
The final deployment and wastewater reproduction are separate matched bundles;
do not substitute the final model/index into the historical experiment.

## Validate and run

After installing a matched deployment release, complete the following checks
from checkout root with the `virocatch` environment active, **before starting
playback or live sequencing**. The supplied MinION configuration uses **256
adaptive and 256 control channels**.
First validate the configuration without Dorado:

```bash
bash scripts/validate_readfish_virocatch_no_dorado.sh \
  configs/readfish_virocatch_hybrid_control_no_dorado.toml
```

Next, ensure the MinKNOW and Dorado services are running on the MinKNOW
workstation, but do not start a sequencing protocol yet. Check Dorado:

```bash
if ! bash scripts/check_minknow_dorado.sh; then
  echo "Stop here: resolve the reported errors, then rerun this check."
fi
```

If the check reports a Dorado socket-access permission error, run the scoped
fix and repeat the check:

```bash
bash scripts/check_minknow_dorado.sh --fix-permissions
bash scripts/check_minknow_dorado.sh
```

For other errors, follow the helper's diagnostics. Group-membership changes
require logging out and back in; inactive services must be restored first.
Proceed only after it prints `MinKNOW/Dorado preflight passed`, then validate
the full configuration:

```bash
bash scripts/validate_readfish_virocatch.sh \
  configs/readfish_virocatch_hybrid_control.toml
```

Prepare separate MinKNOW output folders. Check the service account with
`systemctl show minknow.service -p User -p Group`; these commands assume user/group
`minknow` (substitute if different). All parent directories must be traversable.

```bash
for run_name in virocatch_run minimap_run; do
  PLAYBACK_OUTPUT="$PWD/runs/$run_name/playback_outputs"
  mkdir -p "$PLAYBACK_OUTPUT"
  sudo chgrp minknow "$PLAYBACK_OUTPUT"
  sudo chmod 2775 "$PLAYBACK_OUTPUT"
  sudo -u minknow test -r "$PLAYBACK_OUTPUT"
  sudo -u minknow test -w "$PLAYBACK_OUTPUT"
  sudo -u minknow test -x "$PLAYBACK_OUTPUT"
  printf '%s MinKNOW output: %s\n' "$run_name" "$PLAYBACK_OUTPUT"
done
```

Only after the checks pass, configure MinKNOW: use experiment name/sample ID
`virocatch_run`, enable FASTQ output, select its printed output folder and set
MinKNOW's native **adaptive sampling Off** (Readfish controls it). For playback,
the service must also be able to read the chosen FAST5. Use position `MS00000`
for simulation; for live sequencing, replace it below with your actual position.

```bash
export DEVICE=MS00000
```

Start the MinKNOW protocol, wait for `Sequencing`, then promptly run:

```bash
RUN_NAME=virocatch_run \
OUTPUT_ROOT="$PWD/runs/virocatch_run" \
TOML="$PWD/configs/readfish_virocatch_hybrid_control.toml" \
bash scripts/run_readfish_playback.sh virocatch
```

To run the included minimap2-only comparison configuration, first finish the
ViroCatch run and ensure its Readfish process has stopped. Repeat the Dorado
preflight above, then validate the comparison config **before starting a new run**:

```bash
readfish validate configs/readfish_minimap_control.toml
```

Start a **new, separate MinKNOW run**, using experiment name/sample ID
`minimap_run` and its printed output folder, with native adaptive sampling Off.
Do not run both Readfish processes simultaneously. Once the new run shows
`Sequencing`, run:

```bash
RUN_NAME=minimap_run \
OUTPUT_ROOT="$PWD/runs/minimap_run" \
bash scripts/run_readfish_playback.sh minimap
```

Set `DEVICE`, `RUN_NAME`, or `OUTPUT_ROOT` to override the defaults. ViroCatch
requires an explicit completed `TOML`; the minimap2-only helper retains its
committed default.
The helper's historical filename mentions playback, but it connects Readfish
to whichever MinKNOW protocol is active, including a live experiment.

## Outputs and downstream analysis

ViroCatch enriches reads from human-infecting viruses during sequencing. MinKNOW
writes the resulting reads to FASTQ files in the output directory selected in its UI,
alongside sequencing summaries; the FASTQs are not a virus-only read set.
Readfish logs and decision TSVs are saved under
`$OUTPUT_ROOT/readfish_outputs/`; inspect the log for errors and normal completion.

```text
runs/<run_name>/
├── playback_outputs/   # MinKNOW output location selected in its UI
└── readfish_outputs/   # Created by the Readfish helper
```

Use the completed MinKNOW FASTQs for downstream mapping or taxonomic analysis
appropriate to your experiment. Readfish debug outputs contain chunks, not
necessarily complete reads; do not count chunks directly as viral abundance.

The optional AEF analysis scripts require target references, barcode groups
and adaptive/control channels. See the
[wastewater playback and analysis guide](reproducibility/wastewater_playback/README.md)
for the experiment-specific workflow; it is not required for routine deployment.

## Wastewater MinKNOW playback reproduction

The focused reproduction workflow compares minimap2-only adaptive sampling
with ViroCatch for wastewater samples spiked with Enterovirus or Rhinovirus.
It covers the four MinKNOW playback conditions, two-hour absolute enrichment
factor (AEF) analysis, and generation of the final comparison plot:

Users generate four fresh playback runs from the source FAST5. Historical
FASTQ, sequencing summaries and Readfish outputs are not distributed.

**[Wastewater MinKNOW playback and AEF reproduction](reproducibility/wastewater_playback/README.md)**

The source FAST5 and associated experiment bundle are being prepared for
release. Until the guide's placeholders are replaced with a stable URL,
licence, version, and checksums, the public workflow is documented but cannot
be executed end to end.

## Repository contents

```text
ViroCatch/
├── src/viral_poc/                 # Existing classifier implementation
├── readfish_plugin/               # Experiment-tested Readfish patch
├── configs/                       # Deployment configurations
├── scripts/                       # Installation, validation, and run helpers
├── analysis/                      # Wastewater AEF analysis programs
├── reproducibility/               # Focused wastewater playback guide
├── assets/                        # External-asset locations and checksums
├── tests/                         # Behavior-focused tests
├── pyproject.toml
└── environment.yml
```

The distribution is named `virocatch`, while the import package remains
`viral_poc` for compatibility with the existing Readfish integration. The
retained training and evaluation modules are not required for routine
deployment.

## Troubleshooting

If Readfish reports that the ViroCatch mapper does not implement
`validate_model()`, create a clean environment with the pinned
`readfish==2024.3.0`. The official 2024.3.0 `AlignerABC` interface does not
require that method; the error observed during review came from a separately
modified local Readfish installation. Use a clean environment rather than
changing the experiment-tested plugin for compatibility with a local patch.

For other failures, check the active executables and imports:

```bash
which python
which readfish
readfish --version
python -c "import readfish; print(readfish.__file__)"
python -c "from readfish.plugins.virocatch import Aligner; print('plugin: OK')"
python -c "import viral_poc; print('package: OK')"
```

## Development and licensing

ViroCatch is maintained by CSB5. Report problems through
[GitHub Issues](https://github.com/CSB5/ViroCatch/issues). Contribution guidance
is in [`CONTRIBUTING.md`](CONTRIBUTING.md), and release notes are in
[`CHANGELOG.md`](CHANGELOG.md).

ViroCatch is distributed under GPL-3.0-only. Third-party components and their
applicable licences are documented in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), and project attribution is
recorded in [`NOTICE.md`](NOTICE.md).

Citation information will be added when the manuscript record is available.
