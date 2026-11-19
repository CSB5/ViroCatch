# Final deployment assets

**Download location: pending release.** Model/index files are distributed
outside Git. Until the matched bundle is installed, the repository's ViroCatch
TOMLs are non-runnable templates.

The deployment archive extracts directly into the ViroCatch checkout:

- `assets/models/`: model checkpoint and inference runtime YAML.
- `assets/indexes/`: matched 936-reference minimap2 index.
- `assets/targets/viral_targets.csv`: Readfish target list.
- `assets/metadata/`: included-reference catalog and threshold provenance.
- `assets/release_manifest.yaml`: compatible source revision and matched files.
- `assets/checksums.sha256`: installed-file checksums.
- `configs/`: completed Readfish TOMLs with checkpoint-specific thresholds.

Verify the download against its published `SHA256SUMS`, extract at checkout
root, then check the installed files:

```bash
(cd assets && sha256sum -c checksums.sha256)
```

Use the source revision recorded in the release manifest and keep the
checkpoint, runtime YAML, index and thresholds together. Software binaries
for MinKNOW/Dorado are installed separately.

Follow the [installation and deployment instructions](../README.md).
The [optional wastewater reproduction](../reproducibility/wastewater_playback/README.md)
uses different historical assets under
`.virocatch-assets/wastewater-playback-v1/`; they are not interchangeable
with this deployment.
