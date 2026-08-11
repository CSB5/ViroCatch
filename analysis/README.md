# Playback analysis

The analysis programs produce corrected target-fraction absolute enrichment
factor (AEF), coverage, timing, diagnostic, audit, and optional comparison
outputs.

For the de-identified four-condition workflow, both target-genome comparisons,
and the final wastewater spike-in figure, see
[`docs/wastewater_playback_reproduction.md`](../docs/wastewater_playback_reproduction.md).

For a normal ViroCatch deployment, analyse the ViroCatch playback or completed
live run directly:

```bash
python analysis/analyze_virocatch_playback.py \
  --playback-dir runs/virocatch/playback_outputs \
  --readfish-dir runs/virocatch/readfish_outputs \
  --output-dir runs/virocatch/analysis \
  --truth-reference data/references/truth_reference.fasta \
  --analysis-group target_contig_a=barcode01,barcode02 \
  --analysis-group target_contig_b=barcode03,barcode04
```

This writes corrected AEF and viral-coverage time series, final summaries,
classifier-call metrics, policy-action and observed-outcome diagnostics,
readfish and ViroCatch timing outputs, plots, and `analysis_manifest.json`.
The truth reference and barcode/species analysis groups must describe the
actual experiment.

Minimap-only is not required to run or analyse ViroCatch. To benchmark
ViroCatch against that baseline, use `run_pair.py` to analyse a matched
minimap-only playback and ViroCatch playback together:

```bash
python analysis/run_pair.py \
  --minimap-playback-dir runs/minimap/playback_outputs \
  --minimap-readfish-dir runs/minimap/readfish_outputs \
  --virocatch-playback-dir runs/virocatch/playback_outputs \
  --virocatch-readfish-dir runs/virocatch/readfish_outputs \
  --truth-reference data/references/truth_reference.fasta \
  --output-root runs/analysis \
  --analysis-group target_contig_a=barcode01,barcode02 \
  --analysis-group target_contig_b=barcode03,barcode04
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
