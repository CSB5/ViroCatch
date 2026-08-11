# Reproducibility data and assets

The repository should contain code, small configuration files, checksums, and
download instructions. It should not contain full MinKNOW runs or generated
analysis caches in normal Git history.

The historical internal minimap-only versus ViroCatch benchmark is mounted through the ignored
`.virocatch-assets/` directory. See
[`internal_benchmark_minimap_virocatch.md`](internal_benchmark_minimap_virocatch.md).
Its exact assets are intentionally separate from the future public deployment
assets described below.

## Required external inputs

| Input | Repository-local destination | Distribution |
| --- | --- | --- |
| Minimap2 index | `assets/indexes/sr_train_matched_k13_w5.mmi` | Release asset, object storage, or Git LFS |
| CNN checkpoint | `assets/models/dna_tiny_cnn_ani_oe_checkv_fast_stress_longrf_evalprefix_fastnoise_batch512_width896_100k_seed42_best.ckpt` | Release asset, object storage, or Git LFS |
| Truth reference | `data/references/truth_reference.fasta` | Release asset or a documented build script |
| Playback signal | `data/playback/` | Versioned dataset repository or object storage |
| Barcode metadata | User-selected CSV | Commit only a de-identified table needed by analysis |

The checkpoint exceeds GitHub's ordinary 100 MB per-file limit. If Git LFS is
not guaranteed for every user, publish it as a versioned release asset or in
object storage and provide a stable URL.

Verify the known model, index, and truth-reference bytes:

```bash
(cd assets && sha256sum -c checksums.sha256)
(cd data && sha256sum -c checksums.sha256)
```

The playback dataset needs its own manifest containing every file path,
size, SHA-256 digest, acquisition identifier, flow-cell type, chemistry,
sampling rate, and source MinKNOW version. Do not publish human-derived raw
signal or sample metadata until the data owner confirms consent, governance,
and de-identification requirements.

## Generated data

Keep these outside Git:

- MinKNOW playback output
- readfish FASTQ, PAF, TSV, and log files
- merged post-hoc truth tables
- analysis plots and comparison outputs

The repository `.gitignore` excludes these classes by default.

## Licensing and provenance

Before publishing the reference, index, checkpoint, or playback data, add:

- the source and version of every reference sequence;
- the model training-data provenance and permitted redistribution terms;
- the checkpoint and index generation commands;
- the playback dataset licence and citation;
- confirmation that the payload may be redistributed alongside the repository's
  [`LICENSE`](../LICENSE) and
  [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

Checksums prove byte identity but do not grant redistribution rights.
