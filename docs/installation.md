# Installation

These instructions create a conda environment named `virocatch` with readfish 2024.3.0 and the ViroCatch runtime dependencies.

## 1. Create Environment

Clone the repository and create the environment:

```bash
git clone https://github.com/Ryan-Jaya/ViroCatch.git
cd ViroCatch
conda env create -f environment.yml
```

## 2. Activate Environment

```bash
conda activate virocatch
export PYTHONNOUSERSITE=1
```

Install the readfish/ONT runtime packages:

```bash
python -m pip install --no-cache-dir --retries 10 --timeout 120 -r requirements-runtime.txt
```

The pip install is intentionally separate from `environment.yml`. If a network download fails, rerun this command; the conda environment does not need to be recreated.

Check the active tools:

```bash
which python
which readfish
python -c "import readfish; print(readfish.__file__)"
readfish --version
```

Expected readfish version:

```text
readfish 2024.3.0
```

## 3. Install ViroCatch Python Code

From the repository root:

```bash
python -m pip install -e .
```

Check imports:

```bash
python -c "from viral_poc.ml_ani_benchmark import AniBinaryLightningModule; from viral_poc.ml_features import tensorize_batch; print('viral_poc ok')"
```

If CUDA is not detected by PyTorch, install the PyTorch build that matches your GPU/CUDA driver before continuing.

## 4. Install Readfish Patch

```bash
bash scripts/install_readfish_virocatch_patch.sh
```

The script patches the active Python environment's installed `readfish` package.

To override the detected package location:

```bash
READFISH_PACKAGE_DIR=/path/to/site-packages/readfish bash scripts/install_readfish_virocatch_patch.sh
```

## 5. Validate Without Dorado

This checks the readfish patch, ViroCatch imports, minimap2 index, CNN checkpoint, and model config without connecting to MinKNOW/Dorado:

```bash
bash scripts/validate_readfish_virocatch_no_dorado.sh
```

## 6. Validate With Dorado

```bash
bash scripts/validate_readfish_virocatch.sh
```

Successful validation should print a ViroCatch description including:

```text
Using the virocatch plugin.
CNN batch size: 32.
Inference precision: fp16.
Autocast dtype: torch.float16.
Device: cuda.
```
