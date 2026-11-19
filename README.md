# ViroCatch

ViroCatch enriches human-infecting viruses during nanopore sequencing using
minimap2 with a convolutional neural-network fallback.

> Research software: check the configuration and playback performance before
> using it in a live experiment.

## Install

Use Linux, Conda/Miniforge and an NVIDIA CUDA GPU. Install MinKNOW, its managed
Dorado server and the required basecalling model separately through Oxford
Nanopore Technologies. The experiment used Python 3.10, Readfish 2024.3.0,
MinKNOW core 6.10.12 and Dorado server/client 7.13.6.

```bash
git clone https://github.com/CSB5/ViroCatch.git
cd ViroCatch
REPO_ROOT="$PWD"
conda env create -f environment.yml
conda activate virocatch
export PYTHONNOUSERSITE=1
python -m pip install -e ".[readfish]"
bash scripts/install_readfish_virocatch_patch.sh
```

Use a dedicated environment and the pinned Readfish version. The environment
file is not an exact dependency lockfile. For newer GPUs, including RTX
50-series, replace the provided CUDA 12.1 stack with a compatible
[PyTorch/CUDA build](https://pytorch.org/get-started/locally/) and NVIDIA driver.

### Hardware

The wastewater experiment used an Intel Xeon Platinum 8259CL with 16 vCPUs,
64 GB RAM and an NVIDIA Tesla T4 with 16 GB VRAM. This is the tested setup,
not a measured ViroCatch minimum.

For a new deployment host, use at least
[ONT's MinION Mk1D host specifications](https://nanoporetech.com/document/requirements/minion-mk1d-device-and-it-specifications):
six CPU cores (Intel i5 / AMD Threadripper or better), 16 GB RAM, an NVIDIA
RTX 5060 Laptop GPU or better, and a 1 TB SSD. ONT's minimum does not guarantee
simultaneous real-time adaptive sampling and high-accuracy basecalling;
check throughput with your chosen model and hardware. The experiment used
the fast basecalling model.

## Install the final deployment bundle

**Download location: pending release.** The model and index are external
assets, not included in Git. The repository TOMLs are templates until the
matched bundle is installed.

Download the deployment archive and its `SHA256SUMS`, then run from checkout
root, setting `DOWNLOADS_DIR` to their location:

```bash
DOWNLOADS_DIR="$HOME/Downloads/virocatch-deployment"
(cd "$DOWNLOADS_DIR" && sha256sum -c SHA256SUMS)
tar -xzf "$DOWNLOADS_DIR/virocatch-deployment-v1.0.0.tar.gz" -C "$REPO_ROOT"
(cd assets && sha256sum -c checksums.sha256)
```

This installs `assets/` (checkpoint, runtime YAML, 936-reference index, target
list, reference metadata and release manifest) and completed `configs/`.
Use the source revision in `assets/release_manifest.yaml`; if you switch
revisions, reinstall the package and Readfish patch. Never mix checkpoints,
indexes or calibrated thresholds from different bundles.
See [asset details](assets/README.md).

## Run ViroCatch

Check that the model and index load without Dorado:

```bash
bash scripts/validate_readfish_virocatch_no_dorado.sh \
  configs/readfish_virocatch_hybrid_control_no_dorado.toml
```

Start your MinKNOW sequencing protocol and wait for **Sequencing**, then check
Dorado and the completed configuration:

```bash
bash scripts/check_minknow_dorado.sh
bash scripts/validate_readfish_virocatch.sh \
  configs/readfish_virocatch_hybrid_control.toml
```

Replace `YOUR_MINKNOW_DEVICE` with the position shown in MinKNOW:

```bash
DEVICE=YOUR_MINKNOW_DEVICE \
RUN_NAME=virocatch_run \
OUTPUT_ROOT="$PWD/runs/virocatch_run" \
TOML="$PWD/configs/readfish_virocatch_hybrid_control.toml" \
bash scripts/run_readfish_playback.sh virocatch
```

Despite its filename, the helper connects to an already-running live or
playback protocol; it does not start MinKNOW. Readfish outputs go to
`runs/virocatch_run/readfish_outputs/`. A wastewater FAST5 is not required
for deployment on your own samples.

If the Dorado socket differs, update the TOML caller address and set
`DORADO_SOCKET_PATH` for the preflight helper. Follow its group/permission
diagnostics rather than granting unrestricted socket access.

## Optional: reproduce the wastewater figure

The [two-hour wastewater playback guide](reproducibility/wastewater_playback/README.md)
covers four minimap2/ViroCatch conditions and generates the manuscript AEF
comparison figure. It uses a **separate** historical assets bundle and FAST5;
do not substitute the final deployment model/index. Its data download is
pending release.

## Support and licensing

Report problems through [GitHub Issues](https://github.com/CSB5/ViroCatch/issues).
See [CONTRIBUTING.md](CONTRIBUTING.md) for development and
[CHANGELOG.md](CHANGELOG.md) for changes.

Source code is GPL-3.0-only; see [LICENSE](LICENSE),
[third-party notices](THIRD_PARTY_NOTICES.md) and [attribution](NOTICE.md).
External assets/data have their own release terms. Manuscript and citation
links will be added when available.
