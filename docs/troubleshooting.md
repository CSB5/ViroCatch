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

## MinKNOW Group and Dorado Socket Permissions

Dorado is installed with ONT/MinKNOW software, not through `environment.yml`.

Run the repository preflight before full validation or playback:

```bash
bash scripts/check_minknow_dorado.sh
```

If it reports that the current account is not in the `minknow` group:

```bash
sudo usermod -a -G minknow "$USER"
sudo reboot
```

After reconnecting, reactivate the conda environment and rerun the preflight.
If group membership is active but it reports that the socket is not writable:

```bash
bash scripts/check_minknow_dorado.sh --fix-permissions
```

This grants group traversal/write access without making the socket
world-writable. The socket can be recreated when Dorado restarts, so rerun the
preflight after MinKNOW/Dorado service restarts.

These checks address errors involving:

```text
ipc:///var/lib/minknow/data/.dorado/dorado-basecall-server.sock
```

For manual diagnosis:

```bash
id
getent group minknow
namei -l /var/lib/minknow/data/.dorado/dorado-basecall-server.sock
systemctl is-active minknow.service
systemctl is-active doradod.service
sudo ls -ld /var/lib/minknow/data/.dorado
sudo ls -l /var/lib/minknow/data/.dorado/dorado-basecall-server.sock
```

Do not run readfish itself with `sudo`.

## `KeyError: 'short_strand'`

If `readfish targets` fails with:

```text
KeyError: 'short_strand'
```

first confirm that a MinKNOW playback protocol was started before readfish.
Wait until the MinKNOW UI reports `Sequencing` and its timer is advancing, then
retry with a new run name and output directory. The `--wait-for-ready` period
begins too late to cover a missing active protocol.

Readfish 2024.3.0 emits a warning because it was tested against MinKNOW 6.0
while this benchmark pins MinKNOW 6.10.12. Record the warning. If
`short_strand` is still missing during confirmed active sequencing, treat that
as a real compatibility failure rather than suppressing it.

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
