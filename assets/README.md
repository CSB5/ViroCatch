# Model and Index Assets

Large binary assets are not committed yet.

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

Use Git LFS when committing the final `.mmi` and `.ckpt` files:

```bash
git lfs install
git lfs track "*.mmi" "*.ckpt"
git add .gitattributes assets/indexes/*.mmi assets/models/*.ckpt
```

Update `configs/readfish_virocatch_hybrid_control.toml` if your assets are stored elsewhere.
