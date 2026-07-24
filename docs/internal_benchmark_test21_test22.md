# Private Test 21/22 reproducibility benchmark

This workflow reproduces the historical paired playback without committing
restricted signal data, the model, the index, or private metadata to Git.
It is separate from the public deployment profile.

## Prepare the downloaded bundle

Download `benchmark-test21-test22-v1` to durable local SSD storage. From the
repository root, verify it and create an ignored repository-local link:

```bash
python scripts/prepare_benchmark_bundle.py \
  /path/to/benchmark-test21-test22-v1
```

Full verification checks the bundle against the independent hashes pinned at
`configs/benchmarks/benchmark-test21-test22-v1/bundle_checksums.sha256` and
reads the complete playback FAST5. If this exact download has already passed
those repository-pinned checksums, use `--skip-checksums` to check its required
layout and create the link.

The benchmark profile deliberately uses:

- the same mappy-rs index in Test 21 and Test 22;
- the target CSV in Test 21 only;
- the CNN checkpoint and model configuration in Test 22 only;
- the historical Test 22 thresholds `0.76`, `0.16`, `0.04`, `0.01`, `0.01`.

## Validate the runtime

```bash
conda activate virocatch
bash scripts/install_readfish_virocatch_patch.sh
readfish validate \
  configs/benchmarks/benchmark-test21-test22-v1/test21_minimap.toml
readfish validate \
  configs/benchmarks/benchmark-test21-test22-v1/test22_virocatch.toml
```

The ViroCatch validation must select CUDA. A CPU fallback is not equivalent to
the historical real-time condition.

## Run the paired playback

For each condition, use the bundle's `playback/source.fast5`, a two-hour loop,
the `MS00000` simulated position, and the FAST basecalling model recorded in
`manifests/experiment.json`. Start a fresh MinKNOW playback immediately before
each readfish command.

Test 21:

```bash
PROFILE=benchmark-test21-test22-v1 \
RUN_NAME=test21_minimap \
OUTPUT_ROOT="$PWD/runs/test21_minimap" \
bash scripts/run_readfish_playback.sh minimap
```

Test 22:

```bash
PROFILE=benchmark-test21-test22-v1 \
RUN_NAME=test22_virocatch \
OUTPUT_ROOT="$PWD/runs/test22_virocatch" \
bash scripts/run_readfish_playback.sh virocatch
```

Set MinKNOW's output location to the large persistent SSD, not the root drive.
After each playback finishes, link its final MinKNOW run directory at
`runs/<condition>/playback_outputs/FINAL_RUN_FOLDER`.

## Generate individual and comparison outputs

```bash
python analysis/run_pair.py \
  --minimap-playback-dir runs/test21_minimap/playback_outputs/FINAL_RUN_FOLDER \
  --minimap-readfish-dir runs/test21_minimap/readfish_outputs \
  --virocatch-playback-dir runs/test22_virocatch/playback_outputs/FINAL_RUN_FOLDER \
  --virocatch-readfish-dir runs/test22_virocatch/readfish_outputs \
  --truth-reference .virocatch-assets/benchmark-test21-test22-v1/analysis/truth_reference.fasta \
  --output-root runs/analysis \
  --analysis-group Enterovirus_68__contig001=barcode10,barcode11,barcode12,barcode13,barcode14,barcode15 \
  --analysis-group Rhinovirus_89__contig001=barcode16,barcode17,barcode18,barcode19,barcode20,barcode21
```

Archive the bundle manifest, repository commit, environment capture, run logs,
individual analysis outputs, and comparison output together.
