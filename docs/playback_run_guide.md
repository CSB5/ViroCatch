# Playback Run Guide

This guide describes the default public deployment profile. To reproduce the
historical private Test 21/22 pair, use
[`internal_benchmark_test21_test22.md`](internal_benchmark_test21_test22.md)
instead.

## Pre-Run Checklist

```bash
cd /path/to/ViroCatch
conda env create -f environment.yml
conda activate virocatch
python -m pip install -r requirements-runtime.txt
python -m pip install -e .
bash scripts/install_readfish_virocatch_patch.sh
bash scripts/validate_readfish_virocatch.sh
```

Confirm Dorado socket permissions if validation hangs at caller initialization:

```bash
bash scripts/check_minknow_dorado.sh
```

The helper prints the group-membership or permission correction when needed.
Do not run readfish with `sudo` or make the socket world-writable.

## Run ViroCatch

```bash
conda activate virocatch
cd /path/to/ViroCatch
RUN_NAME=virocatch_run \
OUTPUT_ROOT="$PWD/runs/virocatch" \
bash scripts/run_readfish_playback.sh virocatch
```

Start MinKNOW playback in the GUI first and wait until the UI reports
`Sequencing` and its timer is advancing. Readfish creates its MinKNOW client
before its readiness wait; launching it before an active protocol can produce
`KeyError: 'short_strand'`. Use a unique output directory and wait for both
MinKNOW and readfish to finish.

MinKNOW writes its playback output under its configured data directory. Copy
or link the final run folders into the matching `runs/*/playback_outputs`
locations before analysis.

## Analyse the ViroCatch run

```bash
python analysis/analyze_virocatch_playback.py \
  --playback-dir runs/virocatch/playback_outputs/FINAL_RUN_FOLDER \
  --readfish-dir runs/virocatch/readfish_outputs \
  --output-dir runs/virocatch/analysis \
  --truth-reference data/references/truth_reference.fasta \
  --analysis-group Enterovirus_68__contig001=barcode10,barcode11,barcode12,barcode13,barcode14,barcode15 \
  --analysis-group Rhinovirus_89__contig001=barcode16,barcode17,barcode18,barcode19,barcode20,barcode21
```

This produces ViroCatch-specific AEF, coverage, classifier, policy/action,
timing, and audit outputs. The truth reference and analysis groups must match
the experiment.

## Optional minimap-only comparison

Minimap-only is an experimental control, not a ViroCatch deployment
requirement. Use it when measuring ViroCatch's improvement over the mapper
baseline.

Generate and validate its configuration:

```bash
python scripts/build_targets_from_index.py
readfish validate configs/readfish_minimap_control.toml
```

Start a fresh playback from the same immutable signal and with the same
MinKNOW settings, then run:

```bash
RUN_NAME=minimap_playback \
OUTPUT_ROOT="$PWD/runs/minimap" \
bash scripts/run_readfish_playback.sh minimap
```

Run the two conditions sequentially, never simultaneously. After both are
complete, generate their individual analyses and paired comparison with
`analysis/run_pair.py`, as documented in
[`../analysis/README.md`](../analysis/README.md).

## Monitoring Slow Batches

The readfish log reports:

```text
Slow batches (>0.80s): X/Y
```

The ViroCatch wrapper also logs timing:

```text
ViroCatch wrapper timing: reads=... cnn=... cnn_inference=... total=...
```

On CUDA-capable GPUs, fp16 inference can reduce ViroCatch CNN latency compared with fp32/full precision inference.
