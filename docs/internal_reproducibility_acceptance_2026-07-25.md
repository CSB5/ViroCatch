# Internal fresh-machine reproducibility acceptance

This record documents the private minimap-only versus ViroCatch acceptance run completed on
2026-07-25. It is an internal benchmark record and is not part of the future
public deployment profile.

## Scope

The test started from a clean clone of:

```text
Repository commit: 55a75433ce865b680b17678cf083f6deebd39dfb
Branch: reproducibility/fresh-machine-playback
Benchmark bundle: benchmark-minimap-virocatch-v1
```

The Conda environment was recreated from `environment.yml`; runtime
requirements and the editable package were installed from the repository; the
readfish patch was installed; benchmark checksums, generated runtime model
configuration, minimap-only, ViroCatch, and static repository validation all passed.

The paired playback used the same private FAST5, index, target CSV, checkpoint,
basecalling model, and analysis settings as the historical benchmark. The
minimap-only and ViroCatch conditions each ran for one hour. This
accepts reproducibility at the one-hour horizon, not completion of the
historical two-hour duration.

## Host and runtime

```text
Operating system: Ubuntu 24.04 x86-64
Machine: 16 vCPU, 64 GiB RAM
GPU: Tesla T4, 15 GiB
Kernel: 7.0.0-1007-aws
NVIDIA driver: 580.173.02
MinKNOW core: 6.10.12
Dorado server: 7.13.6
readfish: 2024.3.0
```

ViroCatch validation selected CUDA with fp16 inference.

## Time-matched result

The fresh one-hour tables were compared with the first 60 minutes of the
historical two-hour tables. Barcode 21 ended at 59 minutes in the fresh
tables, so its historical value was selected at the same available endpoint.

| Workflow | Pearson r | Spearman rho | AEF MAE | AEF MAPE | Within 10% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Minimap-only | 0.9945 | 0.9650 | 0.0421 | 3.15% | 11/12 |
| ViroCatch | 0.9965 | 0.9790 | 0.0537 | 3.03% | 12/12 |

The paired aggregate mechanism was also reproduced:

| ViroCatch / minimap-only ratio | Historical first hour | Fresh machine |
| --- | ---: | ---: |
| Control total bases | 1.0003 | 0.9998 |
| Control target bases | 1.0012 | 0.9990 |
| Adaptive total bases | 0.7521 | 0.7488 |
| Adaptive target bases | 0.9822 | 0.9871 |

The fresh ViroCatch run therefore retained approximately 98.7% of adaptive
target bases while reducing adaptive total bases to approximately 74.9% of
the minimap-only total. This closely matches the historical first-hour result.

The minimap-only manifest contained 256 observed adaptive channels and 255
observed control channels. Manifest counts represent channels present in the
readfish TSV; an unobserved configured channel is absent. The ViroCatch
manifest contained 256 observed adaptive and 256 observed control channels.
The paired control totals agreed to within approximately 0.1%, providing no
evidence of a material allocation discrepancy.

## Artifact identity

The compact comparison archive is stored outside Git:

```text
fresh_minimap_vs_virocatch_1h_comparison_data.tar.gz
SHA-256: afd81e1c16ca5ddd9eea16c2cdbe3c2bdfef4205dbf011619fe3dd6585c1f35f
```

The archive contains the two analysis manifests, corrected-AEF tables,
viral-coverage tables, individual summaries, and paired comparison summary.
It does not contain the restricted FAST5, FASTQ, checkpoint, or index.

## Acceptance conclusion

The clean-machine installation, private bundle preparation, minimap-only
playback, ViroCatch playback, corrected-AEF analyses, and paired comparison
completed end-to-end. The time-matched aggregate and barcode-level agreement
supports successful reproducibility at the one-hour horizon. This is not a
claim of bit-for-bit identity, and the internal benchmark assets remain
separate from the future public deployment profile.
