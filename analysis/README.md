# Playback analysis

The analysis programs reproduce the corrected target-fraction absolute
enrichment factor (AEF), coverage, timing, diagnostic, and comparison outputs
used by the playback benchmark.

Use `run_pair.py` to analyse a minimap-only playback and a ViroCatch playback
together:

```bash
python analysis/run_pair.py \
  --minimap-playback-dir runs/minimap/playback_outputs \
  --minimap-readfish-dir runs/minimap/readfish_outputs \
  --virocatch-playback-dir runs/virocatch/playback_outputs \
  --virocatch-readfish-dir runs/virocatch/readfish_outputs \
  --truth-reference data/references/truth_reference.fasta \
  --output-root runs/analysis \
  --analysis-group Enterovirus_68__contig001=barcode10,barcode11,barcode12,barcode13,barcode14,barcode15 \
  --analysis-group Rhinovirus_89__contig001=barcode16,barcode17,barcode18,barcode19,barcode20,barcode21
```

Each playback path may be the final MinKNOW run directory or a parent
experiment directory, but it must contain exactly one sequencing summary
below it. MinKNOW commonly nests the final directory as
`EXPERIMENT/EXPERIMENT/TIMESTAMP_POSITION_RUNID`; the innermost directory
contains the sequencing summary and `fastq_pass`/`fastq_fail` trees. Each
readfish path must contain exactly one readfish TSV and may contain one
readfish log and mapper PAF.

The analysis writes large per-read truth caches. Keep `runs/` outside Git.
Use `--rebuild-truth-cache` when the reference, MAPQ threshold, or classifier
inputs change.

`channel_counts` in each analysis manifest counts unique channels observed in
the readfish TSV, not configured channels. A short playback can therefore
report 255 control channels when one configured control channel produced no
readfish record. Confirm that the same channel also has no sequencing-summary
read before accepting the difference.
