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

The repository contains checksums and placeholder directories. Do not publish
the model or index until their training/reference provenance and redistribution
permissions are documented. Once authorized, distribute them through a
versioned release, object storage, or Git LFS with their applicable terms and
attribution.

Repository-local placement:

```text
assets/indexes/
assets/models/
```

After download:

```bash
(cd assets && sha256sum -c checksums.sha256)
python scripts/build_targets_from_index.py
```

## Create a deployment model configuration

Do not manually copy training metadata paths or calculate taxonomy-head counts.
After training finishes, generate a self-contained inference configuration
directly from the training YAML and checkpoint:

```bash
python scripts/build_runtime_model_config.py \
  --training-config /path/to/training_config.yaml \
  --checkpoint /path/to/model.ckpt \
  --output assets/models/model_runtime.yaml
```

The generated YAML contains only the model architecture and:

```yaml
data:
  runtime_taxonomy_counts:
    num_species: ...
    num_genus: ...
    num_family: ...
```

The values come from the checkpoint taxonomy-head tensor shapes, so they
cannot be forgotten or guessed. The ViroCatch readfish plugin also infers
these values from the checkpoint when an older runtime YAML omits them.
