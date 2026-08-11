# ViroCatch

ViroCatch is a hybrid human-infecting viral adaptive sampling workflow for Oxford Nanopore sequencing using a modified `readfish` plugin.

It is designed for human-infecting virus detection and enrichment, matching the scope of the minimap2 reference set and CNN training data.

The ViroCatch readfish mode applies:

1. ViroCatch-tuned minimap2 first.
2. ViroCatch CNN fallback for reads that do not pass the minimap2 rule.

This repository contains the ViroCatch Python code, readfish patch files,
hybrid readfish configuration, playback/live-run helpers, and the post-run
analysis workflow. A minimap-only configuration is also included as an
optional experimental baseline; it is not required to deploy ViroCatch.

> Status: research software. Validate with MinKNOW playback before any live
> sequencing run.

## Repository Layout

```text
ViroCatch/
├── environment.yml            # Conda environment for ViroCatch/readfish
├── src/viral_poc/             # ViroCatch model/data utility code
├── readfish_plugin/           # Patched readfish files and virocatch plugin wrapper
├── configs/                   # Example readfish and model configs
├── scripts/                   # Install/validate/playback helper scripts
├── analysis/                  # Corrected-AEF and comparison analysis
├── docs/                      # Detailed usage notes
├── assets/                    # External model/index/target locations
└── data/                      # External playback/reference data locations
```

## Requirements

- Linux workstation with MinKNOW playback/live sequencing support
- Conda-compatible environment manager; Miniforge is recommended
- Python 3.10
- `readfish` 2024.3.0
- MinKNOW with Dorado basecall server installed separately from this conda environment
- CUDA-capable GPU recommended
- ViroCatch minimap2 index (`.mmi`)
- ViroCatch CNN checkpoint (`.ckpt`)

The recommended conda environment name is `virocatch`. The name itself is not hard-coded; the important requirement is that `readfish`, ViroCatch, and their dependencies are installed in the same active environment.

If `conda` is not installed, install
[Miniforge](https://github.com/conda-forge/miniforge#unix-like-platforms-macos-linux--wsl)
before continuing. Install it on a filesystem with enough space for the
environment.

## MinKNOW/Dorado Prerequisite

For playback or live adaptive sampling, ViroCatch/readfish connects to the Dorado basecall server created by MinKNOW. Dorado is not installed by `environment.yml`.

Before running `readfish validate` or `readfish targets`, check that the Dorado service and socket exist:

```bash
bash scripts/check_minknow_dorado.sh
```

The example TOML expects this socket:

```toml
address = "ipc:///var/lib/minknow/data/.dorado/dorado-basecall-server.sock"
```

If readfish cannot connect to Dorado, see [docs/troubleshooting.md](docs/troubleshooting.md).

## Quick Install

Create the conda environment:

```bash
git clone <repository-url> ViroCatch
cd ViroCatch
conda env create -f environment.yml
```

Activate the ViroCatch environment:

```bash
conda activate virocatch
export PYTHONNOUSERSITE=1
```

Install the readfish/ONT runtime packages:

```bash
python -m pip install --no-cache-dir --retries 10 --timeout 120 -r requirements-runtime.txt
```

`mappy=2.30` is installed as a prebuilt Bioconda package by
`environment.yml`. It is intentionally not installed from PyPI because its
source distribution can fail to build in pip's isolated build environment.

Install the ViroCatch Python package in editable mode:

```bash
python -m pip install -e .
```

If CUDA is not detected by PyTorch, install the PyTorch build that matches your GPU/CUDA driver, then re-run the validation steps below.

Install the patched readfish files:

```bash
bash scripts/install_readfish_virocatch_patch.sh
```

Place the final ViroCatch assets at the paths expected by the TOML:

```text
assets/indexes/sr_train_matched_k13_w5.mmi
assets/models/dna_tiny_cnn_ani_oe_checkv_fast_stress_longrf_evalprefix_fastnoise_batch512_width896_100k_seed42_best.ckpt
```

Confirm imports:

```bash
which python
which readfish
python -c "import readfish; print(readfish.__file__)"
readfish --version
python -c "from readfish.plugins.virocatch import Aligner; print('virocatch plugin ok')"
python -c "from viral_poc.ml_ani_benchmark import AniBinaryLightningModule; from viral_poc.ml_features import tensorize_batch; print('viral_poc ok')"
```

Validate the ViroCatch runtime without requiring a Dorado socket:

```bash
bash scripts/validate_readfish_virocatch_no_dorado.sh
```

Then validate the full Dorado playback/live TOML on a MinKNOW machine with the Dorado socket running:

```bash
bash scripts/check_minknow_dorado.sh
bash scripts/validate_readfish_virocatch.sh
```

For the private minimap-only versus ViroCatch profile, prepare the external bundle and run its
combined validation:

```bash
python scripts/prepare_benchmark_bundle.py /path/to/benchmark-minimap-virocatch-v1
bash scripts/validate_benchmark_profile.sh
```

## Important Configuration

The ViroCatch mapper block is in:

```text
configs/readfish_virocatch_hybrid_control.toml
```

Key settings:

```toml
[mapper_settings.virocatch]
preset = "sr"
mapq_threshold = 0
min_cnn_bases = 200
max_cnn_bases = 1000
cnn_threshold_200bp = 0.48
cnn_threshold_400bp = 0.03
cnn_threshold_600bp = 0.01
cnn_threshold_800bp = 0.01
cnn_threshold_1000bp = 0.01
cnn_batch_size = 32
inference_precision = "fp16"
```

Use `inference_precision = "fp16"` on CUDA-capable GPUs to reduce CNN inference latency during adaptive sampling.

## Assets

The final model checkpoint and minimap2 index should be placed under `assets/` when they are ready. They are not committed yet. See [assets/README.md](assets/README.md).

When exporting a newly trained checkpoint, generate its path-free runtime YAML
instead of manually entering taxonomy dimensions:

```bash
python scripts/build_runtime_model_config.py \
  --training-config /path/to/training_config.yaml \
  --checkpoint /path/to/model.ckpt \
  --output assets/models/model_runtime.yaml
```

The script reads the species, genus, and family head sizes from the checkpoint.
See [docs/model_and_index_assets.md](docs/model_and_index_assets.md).

The default TOML uses these repository-relative paths. Add the final assets at these locations before running ViroCatch:

```toml
fn_idx_in = "assets/indexes/sr_train_matched_k13_w5.mmi"
checkpoint = "assets/models/dna_tiny_cnn_ani_oe_checkv_fast_stress_longrf_evalprefix_fastnoise_batch512_width896_100k_seed42_best.ckpt"
ml_config = "configs/train_ani_dna_cnn_oe_checkv_fast_stress_longrf_evalprefix_fastnoise_batch512_width896_100k.yaml"
ml_config_root = "."
```

## Reproducibility Workflow

Start with the complete fresh-machine checklist:

- [Fresh machine deployment](docs/fresh_machine_deployment.md)
- [Playback run guide](docs/playback_run_guide.md)
- [Private minimap-only versus ViroCatch benchmark](docs/internal_benchmark_minimap_virocatch.md)
- [Private fresh-machine acceptance record](docs/internal_reproducibility_acceptance_2026-07-25.md)
- [Analysis guide](analysis/README.md)
- [De-identified wastewater playback workflow](docs/wastewater_playback_reproduction.md)
- [Data and asset policy](docs/reproducibility_data.md)
- [Tested environment](docs/tested_environment.md)

The private benchmark guide uses an external, checksum-verified bundle and
does not place restricted data in Git. The default playback commands below
use the separate public deployment profile.

After installing the runtime and placing the external assets, validate the
ViroCatch configuration:

```bash
conda activate virocatch
cd /path/to/ViroCatch
bash scripts/validate_readfish_virocatch.sh
```

Start a playback or live sequencing protocol in MinKNOW. Wait until the UI
reports `Sequencing` and its timer is advancing, then start ViroCatch:

```bash
RUN_NAME=virocatch_run \
OUTPUT_ROOT="$PWD/runs/virocatch" \
bash scripts/run_readfish_playback.sh virocatch
```

Despite its historical filename, this helper connects readfish to the active
MinKNOW protocol and can be used for either playback or a live run. Validate
with playback before using ViroCatch on a biological sample.

After the protocol and readfish finish, analyse the ViroCatch run:

```bash
python analysis/analyze_virocatch_playback.py \
  --playback-dir runs/virocatch/playback_outputs/FINAL_RUN_FOLDER \
  --readfish-dir runs/virocatch/readfish_outputs \
  --output-dir runs/virocatch/analysis \
  --truth-reference data/references/truth_reference.fasta \
  --analysis-group target_contig_a=barcode01,barcode02 \
  --analysis-group target_contig_b=barcode03,barcode04
```

The analysis produces corrected target-fraction AEF over time, viral coverage,
ViroCatch classifier and action diagnostics, readfish/ViroCatch timing tables
and plots, and an auditable analysis manifest. Replace the example truth
reference and analysis groups with those for your experiment.

Minimap-only is useful when evaluating whether ViroCatch improves enrichment
over the mapper baseline. It is not part of the normal ViroCatch deployment
path. For a controlled paired comparison, run the same immutable playback
signal sequentially under both conditions and use `analysis/run_pair.py`; see
[the playback guide](docs/playback_run_guide.md) and
[analysis guide](analysis/README.md).

## Troubleshooting

See [docs/troubleshooting.md](docs/troubleshooting.md).

Common checks:

```bash
which python
which readfish
python -c "import readfish; print(readfish.__file__)"
readfish --version
```

If Python imports user-site packages unexpectedly, run:

```bash
export PYTHONNOUSERSITE=1
```

## License, Source, and Third-Party Material

ViroCatch is released under **GNU GPL version 3 only (GPL-3.0-only)**.
The complete, unmodified license text is in
[`LICENSE`](LICENSE), and component-specific provenance, notices, and open
questions are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

ViroCatch includes modified files based on
[ReadFish](https://github.com/LooseLab/readfish) tag `v2024.3.0`, exact commit
`2c63712af7cd7741ed280410e77e1741300f742a`. The modified files replace parts
of an installed ReadFish package through
[`scripts/install_readfish_virocatch_patch.sh`](scripts/install_readfish_virocatch_patch.sh).
Their corresponding ViroCatch source is under `readfish_plugin/`; the remaining
project source and the build/install configuration are present in this
repository.

ReadFish 2024.3.0 has an unresolved upstream license conflict: its root
`LICENSE` and the license file in its wheel contain GPLv3, while its
`pyproject.toml` and wheel metadata declare MIT. ViroCatch does not claim that
this conflict has been resolved and does not label the affected source as MIT.
GPL-3.0-only is the conservative release position while modified ReadFish
source is distributed. ReadFish also contains `read_until` files under
MPL-2.0; their license is preserved under `LICENSES/` and described in the
third-party notices.

The repository does not currently ship the referenced CNN checkpoint,
minimap2 index, reference FASTA, playback signal, or raw sequencing reads.
Biological data, reference sequences and databases, model weights, sample
metadata, and generated artifacts can have separate license, consent,
governance, privacy, and attribution terms. Do not add or redistribute those
materials until their provenance and permissions are recorded. A future wheel,
binary, environment archive, or container must provide corresponding source
and the build/install material required by the applicable licenses, together
with every bundled component's own notices.

## Acknowledgements and Citation

This work modifies ReadFish from Loose Lab and uses Oxford Nanopore
MinKNOW/Dorado playback for adaptive sampling validation. Please cite:

> Payne, A., Holmes, N., Clarke, T., Munro, R., Debebe, B. J., & Loose, M.
> (2021). Readfish enables targeted nanopore sequencing of gigabase-sized
> genomes. *Nature Biotechnology*, 39, 442–450.
> <https://doi.org/10.1038/s41587-020-00746-x>
