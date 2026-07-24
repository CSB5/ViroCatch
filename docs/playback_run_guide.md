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
python scripts/build_targets_from_index.py
bash scripts/validate_readfish_virocatch.sh
readfish validate configs/readfish_minimap_control.toml
```

Confirm Dorado socket permissions if validation hangs at caller initialization:

```bash
bash scripts/check_minknow_dorado.sh
```

The helper prints the group-membership or permission correction when needed.
Do not run readfish with `sudo` or make the socket world-writable.

## Run the minimap-only control

```bash
conda activate virocatch
cd /path/to/ViroCatch
RUN_NAME=minimap_playback \
OUTPUT_ROOT="$PWD/runs/minimap" \
bash scripts/run_readfish_playback.sh minimap
```

Start MinKNOW playback in the GUI first and wait until the UI reports
`Sequencing` and its timer is advancing. Readfish creates its MinKNOW client
before its readiness wait; launching it before an active protocol can produce
`KeyError: 'short_strand'`. Use a unique output directory and wait for both
MinKNOW and readfish to finish.

## Run ViroCatch

Start a new MinKNOW playback from the same immutable source signal:

```bash
RUN_NAME=virocatch_playback \
OUTPUT_ROOT="$PWD/runs/virocatch" \
bash scripts/run_readfish_playback.sh virocatch
```

MinKNOW writes its playback output under its configured data directory. Copy
or link the final run folders into the matching `runs/*/playback_outputs`
locations before analysis.

## Analyse

```bash
python analysis/run_pair.py \
  --minimap-playback-dir runs/minimap/playback_outputs/FINAL_RUN_FOLDER \
  --minimap-readfish-dir runs/minimap/readfish_outputs \
  --virocatch-playback-dir runs/virocatch/playback_outputs/FINAL_RUN_FOLDER \
  --virocatch-readfish-dir runs/virocatch/readfish_outputs \
  --truth-reference data/references/truth_reference.fasta \
  --output-root runs/analysis \
  --analysis-group Enterovirus_68__contig001=barcode10,barcode11,barcode12,barcode13,barcode14,barcode15 \
  --analysis-group Rhinovirus_89__contig001=barcode16,barcode17,barcode18,barcode19,barcode20,barcode21
```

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
