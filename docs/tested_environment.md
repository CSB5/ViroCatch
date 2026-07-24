# Tested environment

The historical paired playback that informed this repository reported:

```text
Operating system: Ubuntu 22.04 x86-64
CPU allocation: 16 threads
MinKNOW core: 6.10.12
Dorado server: 7.13.6
Dorado model: dna_r10.4.1_e8.2_400bps_fast@v5.2.0
readfish: 2024.3.0
minknow-api: 6.10.1
ont-pybasecall-client-lib: 7.13.6
mappy: 2.30
mappy-rs: 0.0.7
Python: 3.10
NumPy: 1.26.4
pandas: 2.3.3
matplotlib: 3.10.7
seaborn: 0.13.2
PyTorch: 2.12.0
PyTorch Lightning: 2.6.5
```

The run log reported CUDA with fp16 autocast.

A fresh Ubuntu 24.04 reproduction candidate has passed the host GPU check with:

```text
Machine class: 16 vCPU, 64 GiB RAM, Tesla T4 (15 GiB)
Kernel: 7.0.0-1007-aws
NVIDIA driver: 580.173.02
MinKNOW core: 6.10.12
Dorado server: 7.13.6
```

This only verifies the host and installed components; the paired playback is
not accepted until `torch.cuda.is_available()`, both readfish validations, both
playbacks, and the comparison analysis pass.

Software versions alone are insufficient. Archive the output of
`scripts/capture_environment.sh`, the machine image identifier, the repository
commit, and all data/asset checksums with every accepted benchmark.
