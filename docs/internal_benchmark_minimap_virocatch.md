# Private minimap-only versus ViroCatch reproducibility benchmark

This workflow reproduces the historical paired playback without committing
restricted signal data, the model, the index, or private metadata to Git.
It is separate from the public deployment profile.

## Prepare the downloaded bundle

Download `benchmark-minimap-virocatch-v1` to durable local SSD storage. From the
repository root, verify it and create an ignored repository-local link:

```bash
python scripts/prepare_benchmark_bundle.py \
  /path/to/benchmark-minimap-virocatch-v1
```

Full verification checks the bundle against the independent hashes pinned at
`configs/benchmarks/benchmark-minimap-virocatch-v1/bundle_checksums.sha256` and
reads the complete playback FAST5. If this exact download has already passed
those repository-pinned checksums, use `--skip-checksums` to check its required
layout and create the link.

The benchmark profile deliberately uses:

- the same mappy-rs index in the minimap-only and ViroCatch conditions;
- the target CSV in the minimap-only condition only;
- the CNN checkpoint and model configuration in the ViroCatch condition only;
- an inference-only model configuration containing the taxonomy-head counts
  recovered from the checkpoint, so no training metadata is required;
- the historical ViroCatch thresholds `0.76`, `0.16`, `0.04`, `0.01`, `0.01`.

## Validate the runtime

```bash
conda activate virocatch
export PYTHONNOUSERSITE=1
bash scripts/validate_benchmark_profile.sh
```

The ViroCatch validation must select CUDA. A CPU fallback is not equivalent to
the historical real-time condition.

`validate_benchmark_profile.sh` regenerates `virocatch_model_runtime.yaml` from
the committed `virocatch_model_training.yaml` and the private checkpoint, then
requires an exact match before Readfish validation. This exercises the same
export path intended for future deployment models; taxonomy counts are never
entered manually.

If the preflight reports missing group membership, run:

```bash
sudo usermod -a -G minknow "$USER"
sudo reboot
```

Reconnect after the reboot and activate the environment again. If membership
is active but the socket is not writable, run:

```bash
bash scripts/check_minknow_dorado.sh --fix-permissions
```

MinKNOW/Dorado can recreate the socket when its services restart, so rerun the
preflight after a restart. The helper grants access only to the MinKNOW group;
do not run readfish with `sudo` and do not make the socket world-writable.

## Run the paired playback

For each condition, use the bundle's `playback/source.fast5`, a two-hour loop,
the `MS00000` simulated position, and the FAST basecalling model recorded in
`manifests/experiment.json`. Start a fresh MinKNOW playback immediately before
each readfish command. Wait until the MinKNOW UI reports that the playback
protocol is sequencing before launching readfish. The readfish readiness
timeout does not cover the absence of an active protocol.

Use a new `RUN_NAME` and `OUTPUT_ROOT` for every attempt. If an attempt fails,
retain its directory for diagnosis and use a suffix such as `_retry1`; do not
mix a retry with an earlier run's logs.

Minimap-only condition:

```bash
PROFILE=benchmark-minimap-virocatch-v1 \
RUN_NAME=benchmark_minimap_only \
OUTPUT_ROOT="$PWD/runs/benchmark_minimap_only" \
bash scripts/run_readfish_playback.sh minimap
```

ViroCatch condition:

```bash
PROFILE=benchmark-minimap-virocatch-v1 \
RUN_NAME=benchmark_virocatch \
OUTPUT_ROOT="$PWD/runs/benchmark_virocatch" \
bash scripts/run_readfish_playback.sh virocatch
```

Set MinKNOW's output location to the large persistent SSD, not the root drive.
After each playback finishes, link its final MinKNOW run directory at
`runs/<condition>/playback_outputs/FINAL_RUN_FOLDER`.

MinKNOW may nest that directory as
`EXPERIMENT/EXPERIMENT/TIMESTAMP_POSITION_RUNID`. The final directory is the
innermost one containing `sequencing_summary*.txt`, `fastq_pass/`, and
`fastq_fail/`. The analysis also accepts a parent directory when exactly one
sequencing summary exists below it.

## Generate individual and comparison outputs

```bash
python analysis/run_pair.py \
  --minimap-playback-dir runs/benchmark_minimap_only/playback_outputs/FINAL_RUN_FOLDER \
  --minimap-readfish-dir runs/benchmark_minimap_only/readfish_outputs \
  --virocatch-playback-dir runs/benchmark_virocatch/playback_outputs/FINAL_RUN_FOLDER \
  --virocatch-readfish-dir runs/benchmark_virocatch/readfish_outputs \
  --truth-reference .virocatch-assets/benchmark-minimap-virocatch-v1/analysis/truth_reference.fasta \
  --output-root runs/analysis \
  --analysis-group Enterovirus_68__contig001=barcode10,barcode11,barcode12,barcode13,barcode14,barcode15 \
  --analysis-group Rhinovirus_89__contig001=barcode16,barcode17,barcode18,barcode19,barcode20,barcode21
```

Archive the bundle manifest, repository commit, environment capture, run logs,
individual analysis outputs, and comparison output together.

## Five-minute smoke test

Before the two-hour benchmark, run each condition for five minutes using the
same source FAST5, position, kit, basecalling model, and playback settings.
Only the MinKNOW stop time and unique run names should differ. Suggested names
and output roots are:

```text
smoke_minimap_only       runs/smoke_minimap_only
smoke_virocatch          runs/smoke_virocatch
```

Confirm that each smoke run produces a readfish log/TSV and MinKNOW
sequencing summary/FASTQ output, then run `analysis/run_pair.py` against those
two smoke outputs. This catches installation, path, permission, and analysis
problems before the full playback.

## Clean-clone rehearsal

After the smoke test passes and the fixes are committed and pushed, preserve
the private bundle and smoke outputs outside the repository. Do not erase or
rebuild the configured machine: its driver, MinKNOW, simulated-device, and
storage setup are a separate host layer that has already been tested.

Clone the accepted commit into a new directory and create a new conda
environment so no source files or Python packages are inherited from the
development checkout:

```bash
git clone --branch <accepted-branch> --single-branch <repository-url> ViroCatch-clean
cd ViroCatch-clean
conda env create --name virocatch-clean -f environment.yml
conda activate virocatch-clean
export PYTHONNOUSERSITE=1
python -m pip install --no-cache-dir --retries 10 --timeout 120 -r requirements-runtime.txt
python -m pip install -e .
python scripts/prepare_benchmark_bundle.py /path/to/benchmark-minimap-virocatch-v1
bash scripts/validate_benchmark_profile.sh
bash scripts/validate_all.sh
```

Then repeat the two five-minute smoke playbacks and paired analysis from this
clean checkout. This retests the repository and Python environment without
redownloading restricted data or discarding diagnostic outputs. Reprovisioning
another machine would be a stronger, separate host-image test.
