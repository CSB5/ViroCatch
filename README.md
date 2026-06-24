# ViroCatch
Hybrid adaptive-sampling classifier for enriching human-infecting viruses from nanopore sequencing data

> Note: The full ViroCatch deployment model is currently under development.  
> This repository currently provides installation/setup instructions only.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Ryan-Jaya/virocatch.git
cd virocatch
```

### 2. Create a conda environment

```bash
conda create -n virocatch python=3.10 -y
conda activate virocatch
```

### 3. Install required packages

```bash
pip install -r requirements.txt
```

### 4. Verify installation

```bash
python --version
pip list
```

## Status
The deployment model is not ready yet. More detailed usage instructions will be added once the model and pipeline are finalized.
