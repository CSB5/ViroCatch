# Model and Index Assets

The readfish TOML needs:

1. ViroCatch minimap2 `.mmi` index.
2. ViroCatch CNN `.ckpt` checkpoint.
3. ViroCatch CNN YAML config.

Expected repository-local placement:

```text
assets/indexes/sr_train_matched_k13_w5.mmi
assets/models/dna_tiny_cnn_ani_oe_checkv_fast_stress_longrf_evalprefix_fastnoise_batch512_width896_100k_seed42_best.ckpt
configs/train_ani_dna_cnn_oe_checkv_fast_stress_longrf_evalprefix_fastnoise_batch512_width896_100k.yaml
```

The current repository contains placeholder asset directories only. Commit the final model/index files later with Git LFS.

Repository-local placement:

```text
assets/indexes/
assets/models/
```
