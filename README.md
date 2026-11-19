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

The ViroCatch wastewater playback experiment was performed on an Intel Xeon
Platinum 8259CL system with 16 vCPUs, 64 GB RAM and an NVIDIA Tesla T4 GPU
with 16 GB VRAM. This is the experiment-tested configuration, not a measured
minimum for ViroCatch.

For real-time deployment, we expect to need a host meeting or exceeding
[Oxford Nanopore Technologies' MinION Mk1D minimum host specifications](https://nanoporetech.com/document/requirements/minion-mk1d-device-and-it-specifications):
at least six CPU cores (Intel i5 / AMD Threadripper or better), 16 GB RAM,
an NVIDIA RTX 5060 Laptop GPU or better, and a 1 TB SSD. These are ONT's
current host-selection guidelines, not a ViroCatch performance guarantee.
ONT warns that its minimum may not sustain simultaneous adaptive sampling
and high-accuracy basecalling. Validate real-time throughput on your actual
hardware; the manuscript experiment used the fast basecalling model.

This deployment workflow targets Linux with an NVIDIA CUDA GPU. Allow space
for the 36.29 GB wastewater FAST5, extracted assets, four runs and post-hoc
analysis caches; the input size alone is not a sufficient free-space budget.
Check both MinKNOW/Dorado and PyTorch support for your GPU. In particular,
the provided CUDA 12.1 Conda environment is not suitable unchanged for newer
Blackwell/RTX 50-series GPUs; use a GPU-compatible PyTorch/CUDA build and
driver following the [PyTorch installation guidance](https://pytorch.org/get-started/locally/),
and record and validate that software change. See also
[PyTorch's Blackwell support announcement](https://pytorch.org/blog/pytorch-2-7/).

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

The release archive will install files at:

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
After installing the published release, verify the complete matched set with
`(cd assets && sha256sum -c checksums.sha256)`. See
[`assets/README.md`](assets/README.md) for the current release status.
Extract the deployment archive at checkout root so `assets/` and `configs/`
are siblings. Use the source commit specified by its `release_manifest.yaml`.
The final deployment and wastewater reproduction are separate matched bundles;
do not substitute the final model/index into the historical experiment.

## Validate and run

After installing a matched deployment release, first validate its ViroCatch
configuration without Dorado:

```bash
bash scripts/validate_readfish_virocatch_no_dorado.sh \
  configs/readfish_virocatch_hybrid_control_no_dorado.toml
```

On the MinKNOW workstation, start a playback or live sequencing protocol and
wait until its status is `Sequencing`. Then check Dorado and validate the full
configuration:

```bash
bash scripts/check_minknow_dorado.sh
bash scripts/validate_readfish_virocatch.sh \
  configs/readfish_virocatch_hybrid_control.toml
```

Run ViroCatch against the active MinKNOW position (the default simulated
position is `MS00000`):

```bash
RUN_NAME=virocatch_run \
OUTPUT_ROOT="$PWD/runs/virocatch_run" \
TOML="$PWD/configs/readfish_virocatch_hybrid_control.toml" \
bash scripts/run_readfish_playback.sh virocatch
```

To run the included minimap2-only comparison configuration:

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

## Wastewater MinKNOW playback reproduction

The focused reproduction workflow compares minimap2-only adaptive sampling
with ViroCatch for wastewater samples spiked with Enterovirus or Rhinovirus.
It covers the four MinKNOW playback conditions, two-hour absolute enrichment
factor (AEF) analysis, and generation of the final comparison plot:

Users generate four fresh playback runs from the source FAST5. Historical
FASTQ, sequencing summaries and Readfish outputs are not distributed.

**[Wastewater MinKNOW playback and AEF reproduction](reproducibility/wastewater_playback/README.md)**

For fresh-machine workflow acceptance without an eight-hour replay, use the
guide's [15-minute validation route](reproducibility/wastewater_playback/README.md#short-15-minute-validation-route):
four short conditions, separate output directories and duration-aware plots.
This validates the workflow, not the manuscript's two-hour numerical results.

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

Run the repository checks with:

```bash
bash scripts/validate_all.sh
```

ViroCatch is maintained by CSB5. Report problems through
[GitHub Issues](https://github.com/CSB5/ViroCatch/issues). Contribution guidance
is in [`CONTRIBUTING.md`](CONTRIBUTING.md), and release notes are in
[`CHANGELOG.md`](CHANGELOG.md).

ViroCatch is distributed under GPL-3.0-only. Third-party components and their
applicable licences are documented in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), and project attribution is
recorded in [`NOTICE.md`](NOTICE.md).

Citation information will be added when the manuscript record is available.
