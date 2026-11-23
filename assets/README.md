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
├── README.md
├── LICENSES_AND_ATTRIBUTION.md
├── indexes/virocatch_index.mmi
├── metadata/
│   ├── included_genomes.csv
│   └── cnn_thresholds.csv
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
checkout root without changing the current shell's directory:

```bash
(cd assets && sha256sum -c checksums.sha256)
```

The committed `checksums.sha256.template` and `release_manifest.yaml.template`
show the required release metadata but contain no usable hashes or release ID.

The proposed deployment download is `virocatch-deployment-v1.0.0.tar.gz`;
its contents install directly as `assets/` and `configs/` at checkout root.
The reference catalog identifies all 936 deployment references; the threshold
CSV records calibration provenance. Follow the completed runtime YAML and
TOMLs rather than recomputing thresholds from that CSV. Before installation,
verify the actual archive's SHA-256 against the published download manifest,
then verify the installed per-file manifest above. Archive names/versions
remain provisional until release.

Each public bundle must pin its compatible source commit and link to that
revision's guide. Refresh draft paths, source pins and checksums together before
publication; frozen private test packages retain their original revisions.

The separate wastewater bundle belongs under
`.virocatch-assets/wastewater-playback-v1/` and contains different historical
models, indexes and thresholds. It neither requires nor replaces these main
deployment assets. See the
[wastewater guide](../reproducibility/wastewater_playback/README.md).

Current release location: **pending**.

Do not commit checkpoints, indexes, target lists, raw signal, or sequencing
outputs. The repository `.gitignore` excludes these file types.
