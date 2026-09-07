# Matched external deployment release

The ViroCatch deployment files are intentionally excluded from ordinary Git
history. The public download location is pending. Until it is published, the
two ViroCatch files under `configs/` are non-runnable templates and must not be
used for playback or live sequencing.

Each deployment release must be distributed and versioned as one matched set:

```text
assets/
├── checksums.sha256
├── release_manifest.yaml
├── indexes/virocatch_index.mmi
├── models/
│   ├── virocatch_model.ckpt
│   └── virocatch_model_runtime.yaml
└── targets/viral_targets.csv
configs/
├── readfish_virocatch_hybrid_control.toml
└── readfish_virocatch_hybrid_control_no_dorado.toml
```

The completed Readfish TOMLs must contain thresholds calibrated for the exact
checkpoint in the same release. The release manifest must identify the release
and all paired files. After downloading the bundle, verify everything from the
`assets` directory:

```bash
cd assets
sha256sum -c checksums.sha256
```

The committed `checksums.sha256.template` and `release_manifest.yaml.template`
show the required release metadata but contain no usable hashes or release ID.

Current release location: **pending**.

Do not commit checkpoints, indexes, target lists, raw signal, or sequencing
outputs. The repository `.gitignore` excludes these file types.
