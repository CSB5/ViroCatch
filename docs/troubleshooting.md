# Troubleshooting

## Python Imports From User Site

Check:

```bash
python -c "import readfish; print(readfish.__file__)"
```

If Python imports from `~/.local`, use:

```bash
export PYTHONNOUSERSITE=1
```

Then re-check.

## Missing Dependencies

Check core imports:

```bash
python -c "import pandas, torch, pytorch_lightning, mappy; print('ok')"
python -c "from viral_poc.ml_ani_benchmark import AniBinaryLightningModule; from viral_poc.ml_features import tensorize_batch; print('viral_poc ok')"
```

Install only missing packages into the active `virocatch` conda environment.

If `conda env create` succeeds but `readfish` is missing, install or rerun the runtime requirements:

```bash
conda activate virocatch
export PYTHONNOUSERSITE=1
cd /path/to/ViroCatch
python -m pip install --no-cache-dir --retries 10 --timeout 120 -r requirements-runtime.txt
```

## Dorado Socket Timeout

Dorado is installed with ONT/MinKNOW software, not through `environment.yml`.

If validation hangs at `Initialising Caller` and later reports a timeout for:

```text
ipc:///var/lib/minknow/data/.dorado/dorado-basecall-server.sock
```

check:

```bash
systemctl status doradod.service
ls -l /var/lib/minknow/data/.dorado/dorado-basecall-server.sock
```

Fix permissions if needed:

```bash
sudo chmod o+rx /var/lib/minknow/data/.dorado
sudo chmod a+rw /var/lib/minknow/data/.dorado/dorado-basecall-server.sock
```

## Slow Batches

Use fp16 inference on CUDA:

```toml
cnn_batch_size = 32
inference_precision = "fp16"
```

Validate that readfish reports:

```text
Autocast dtype: torch.float16.
Device: cuda.
```

If slow batches remain, inspect:

```text
ViroCatch wrapper timing
Batch timing
```

in the readfish log.
