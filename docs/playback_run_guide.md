# Playback Run Guide

## Pre-Run Checklist

```bash
cd /path/to/ViroCatch
conda env create -f environment.yml
conda activate virocatch
pip install -e .
bash scripts/install_readfish_virocatch_patch.sh
bash scripts/validate_readfish_virocatch.sh
```

Confirm Dorado socket permissions if validation hangs at caller initialization:

```bash
ls -ld /var/lib/minknow/data/.dorado
ls -l /var/lib/minknow/data/.dorado/dorado-basecall-server.sock
```

If needed:

```bash
sudo chmod o+rx /var/lib/minknow/data/.dorado
sudo chmod a+rw /var/lib/minknow/data/.dorado/dorado-basecall-server.sock
```

## Running Playback

```bash
conda activate virocatch
cd /path/to/ViroCatch
bash scripts/validate_readfish_virocatch.sh
```

Run MinKNOW playback and readfish targets using the local experimental command.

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
