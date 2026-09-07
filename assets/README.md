# External deployment assets

The ViroCatch index, checkpoint, and target list are intentionally excluded
from ordinary Git history. Before public release, replace the pending entries
below with stable download links and document the asset bundle's licence and
version.

Place the released files at:

```text
assets/
├── indexes/virocatch_index.mmi
├── models/virocatch_model.ckpt
└── targets/viral_targets.csv
```

The four example Readfish TOMLs under `configs/` use these paths. After
downloading the bundle, verify the published files from this directory:

```bash
cd assets
sha256sum -c checksums.sha256
```

Current release location: **pending**.

Do not commit checkpoints, indexes, target lists, raw signal, or sequencing
outputs. The repository `.gitignore` excludes these file types.
