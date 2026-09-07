# ViroCatch

ViroCatch is a hybrid viral nanopore adaptive sampling classifier for detecting
and enriching human-infecting viruses. It uses minimap2 first and applies a
convolutional neural-network fallback when a read does not pass the minimap2
decision rule.

> Research software: validate every configuration with MinKNOW playback before
> using it in a live sequencing experiment.

The accompanying manuscript is in preparation. A permanent manuscript link
will be added after publication.

## Install

The Python package is tested on Python 3.10–3.12. MinKNOW deployment is
supported on Linux, and the experiment-tested environment uses Python 3.10,
Readfish 2024.3.0, and a MinKNOW-managed Dorado basecall server. A CUDA-capable
GPU is recommended.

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

## Add the deployment assets

The model, index, and target list are versioned external assets rather than Git
objects. Their public download location will be added before release. Place the
downloaded files at:

```text
assets/
├── indexes/virocatch_index.mmi
├── models/virocatch_model.ckpt
└── targets/viral_targets.csv
```

The committed examples already point to these paths. Verify published assets
against [`assets/checksums.sha256`](assets/checksums.sha256); see
[`assets/README.md`](assets/README.md) for the release status.

## Validate and run

First validate imports and the ViroCatch configuration without Dorado:

```bash
bash scripts/validate_readfish_virocatch_no_dorado.sh
```

On the MinKNOW workstation, start a playback or live sequencing protocol and
wait until its status is `Sequencing`. Then check Dorado and validate the full
configuration:

```bash
bash scripts/check_minknow_dorado.sh
bash scripts/validate_readfish_virocatch.sh
```

Run ViroCatch against the active MinKNOW position (the default simulated
position is `MS00000`):

```bash
RUN_NAME=virocatch_run \
OUTPUT_ROOT="$PWD/runs/virocatch_run" \
bash scripts/run_readfish_playback.sh virocatch
```

To run the included minimap2-only comparison configuration:

```bash
RUN_NAME=minimap_run \
OUTPUT_ROOT="$PWD/runs/minimap_run" \
bash scripts/run_readfish_playback.sh minimap
```

Set `DEVICE`, `TOML`, `RUN_NAME`, or `OUTPUT_ROOT` to override the defaults.
The helper's historical filename mentions playback, but it connects Readfish
to whichever MinKNOW protocol is active, including a live experiment.

## Wastewater MinKNOW playback reproduction

The focused reproduction workflow compares minimap2-only adaptive sampling
with ViroCatch for wastewater samples spiked with Enterovirus or Rhinovirus.
It covers the four MinKNOW playback conditions, two-hour absolute enrichment
factor (AEF) analysis, and generation of the final comparison plot:

**[Wastewater MinKNOW playback and AEF reproduction](reproducibility/wastewater_playback/README.md)**

The source FAST5 and associated experiment bundle are awaiting data-owner
approval. Until the guide's placeholders are replaced with an approved URL,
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
