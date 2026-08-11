# Model and Index Assets

Large binary assets are intentionally external to ordinary Git history.

When the final ViroCatch minimap2 index and CNN checkpoint are ready, place them at:

```text
assets/
├── indexes/
│   └── sr_train_matched_k13_w5.mmi
└── models/
    └── dna_tiny_cnn_ani_oe_checkv_fast_stress_longrf_evalprefix_fastnoise_batch512_width896_100k_seed42_best.ckpt
```

The default example TOML points to these repository-relative paths:

```text
assets/indexes/sr_train_matched_k13_w5.mmi
assets/models/dna_tiny_cnn_ani_oe_checkv_fast_stress_longrf_evalprefix_fastnoise_batch512_width896_100k_seed42_best.ckpt
```

Verify the downloaded bytes:

```bash
(cd assets && sha256sum -c checksums.sha256)
python scripts/build_targets_from_index.py
```

The checkpoint is larger than GitHub's normal per-file limit. Publish these
files through a versioned release, object storage, or Git LFS, and document
stable download URLs before declaring the repository independently
reproducible. See `docs/reproducibility_data.md`.
