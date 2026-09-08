#!/usr/bin/env python3
"""Analyse a minimap-only readfish playback run by barcode and target species.

The AEF implementation follows viral_classifier_handover:

    AEF(t) = [adaptive target bases(t) / adaptive total bases(t)] /
             [control target bases(t) / control total bases(t)]

All bases sequenced before a read finishes are included in the denominators,
including truncated/rejected reads. Conditions are assigned from each channel's
fixed readfish condition, so reads absent from the per-read log are not dropped.
Decision reporting deliberately keeps three layers separate: the last genuine
minimap call (retained across a later above-max-chunks timeout), the issued
readfish policy action, and the observed sequencing end reason. Confusion
matrices are calculated once per barcode as viral versus non-viral: post-hoc
mapping to the combined viral reference supplies truth, and the last genuine
online minimap call supplies the prediction.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterator, Sequence

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from _cli import run_cli

try:
    import mappy as mp
except ModuleNotFoundError:
    mp = None

try:
    from Bio import SeqIO
except ModuleNotFoundError:
    SeqIO = None


MINIMAP_TARGET_MODES = {"single_on", "multi_on"}
MINIMAP_NON_TARGET_MODES = {"no_map"}
MINIMAP_CLASSIFIED_MODES = MINIMAP_TARGET_MODES | MINIMAP_NON_TARGET_MODES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Barcode-specific playback analysis with target-fraction AEF.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  One target species:
    %(prog)s --playback-dir RUN_DIR --readfish-dir READFISH_DIR \\
      --output-dir OUTPUT_DIR --target-species target_contig_a \\
      --barcodes barcode01 barcode02

  Multiple target species in one invocation:
    %(prog)s --playback-dir RUN_DIR --readfish-dir READFISH_DIR \\
      --output-dir OUTPUT_DIR \\
      --analysis-group target_contig_a=barcode01,barcode02 \\
      --analysis-group target_contig_b=barcode03,barcode04

  Multiple species for the same barcode are also valid:
    %(prog)s --playback-dir RUN_DIR --readfish-dir READFISH_DIR \
      --output-dir OUTPUT_DIR \
      --analysis-group "reference_contig_a=barcode01" \
      --analysis-group "reference_contig_b=barcode01"
""",
    )
    parser.add_argument("--playback-dir", type=Path, required=True, help="MinKNOW playback run directory containing sequencing summary and fastq_pass/fastq_fail.")
    parser.add_argument("--readfish-dir", type=Path, required=True, help="Directory containing the readfish TSV and log.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output root; plots/ and tables/ are created below it.")
    parser.add_argument("--truth-reference", type=Path, required=True, help="FASTA used for post-hoc viral truth mapping.")
    parser.add_argument("--sequencing-summary", type=Path, help="Explicit sequencing summary; otherwise auto-detected in --playback-dir.")
    parser.add_argument("--readfish-tsv", type=Path, help="Explicit readfish TSV; otherwise auto-detected in --readfish-dir.")
    parser.add_argument("--readfish-log", type=Path, help="Explicit readfish log; otherwise auto-detected when available.")
    parser.add_argument("--mapped-chunks-paf", type=Path, help="Optional online minimap PAF retained in audit output; otherwise auto-detected when available.")
    parser.add_argument("--channels-toml", type=Path, help="Explicit Readfish channel map; otherwise auto-detected in --playback-dir when available.")
    parser.add_argument("--truth-cache", type=Path, help="Existing or destination merged post-hoc truth CSV. A compatible legacy cache in OUTPUT_DIR/tables is reused automatically.")

    parser.add_argument("--target-species", help="Exact reference/species label for use with --barcodes.")
    parser.add_argument("--barcodes", nargs="+", help="Barcodes analysed separately for --target-species.")
    parser.add_argument(
        "--analysis-group",
        action="append",
        default=[],
        metavar="SPECIES=BARCODE1,BARCODE2",
        help=(
            "Repeatable target/barcode group; a barcode may appear in multiple target groups. "
            "Cannot be combined with --target-species/--barcodes."
        ),
    )
    parser.add_argument("--adaptive-condition", default="virocatch", help="Condition value used by readfish for adaptive channels.")
    parser.add_argument("--adaptive-label", default="minimap_only", help="Label used for adaptive results and plots.")
    parser.add_argument("--run-label", default="Minimap-only")
    parser.add_argument("--mapq-min", type=int, default=20, help="Minimum post-hoc target mapping MAPQ.")
    parser.add_argument("--time-bin-seconds", type=float, default=60.0, help="Common cumulative AEF/coverage time-bin width.")
    parser.add_argument("--control-target-pseudocount", type=float, default=1.0, help="Target-base pseudocount while cumulative control target bases are zero.")
    parser.add_argument("--plot-pseudocount-aef", action="store_true", help="Include provisional AEF bins that use the control-target pseudocount. By default they remain in CSV tables but are omitted from plots.")
    parser.add_argument("--truth-minimap-preset", default="map-ont")
    parser.add_argument("--rebuild-truth-cache", action="store_true", help="Ignore and rebuild the cached post-hoc truth table.")
    parser.add_argument("--write-target-reads", action="store_true", help="Also export per-target-read audit tables for each barcode/species.")
    return parser


def normalize_barcode(value: str) -> str:
    raw = str(value).strip()
    if re.fullmatch(r"\d+", raw):
        return f"barcode{int(raw):02d}"
    match = re.fullmatch(r"barcode(\d+)", raw, flags=re.IGNORECASE)
    if match:
        return f"barcode{int(match.group(1)):02d}"
    raise ValueError(f"Invalid barcode {value!r}; expected a number or barcodeNN")


def parse_analysis_groups(args: argparse.Namespace) -> list[tuple[str, list[str]]]:
    simple_supplied = bool(args.target_species or args.barcodes)
    if args.analysis_group and simple_supplied:
        raise ValueError("Use either --analysis-group or --target-species with --barcodes, not both")
    groups: list[tuple[str, list[str]]] = []
    if args.analysis_group:
        for spec in args.analysis_group:
            if "=" not in spec:
                raise ValueError(f"Invalid --analysis-group {spec!r}; expected SPECIES=BARCODE1,BARCODE2")
            species, barcode_text = spec.split("=", 1)
            species = species.strip()
            barcodes = [normalize_barcode(item) for item in barcode_text.split(",") if item.strip()]
            if not species or not barcodes:
                raise ValueError(f"Invalid --analysis-group {spec!r}")
            groups.append((species, list(dict.fromkeys(barcodes))))
    else:
        if not args.target_species or not args.barcodes:
            raise ValueError("Provide --target-species and --barcodes, or one or more --analysis-group values")
        groups.append((args.target_species.strip(), list(dict.fromkeys(normalize_barcode(item) for item in args.barcodes))))
    return groups


def find_one(root: Path, patterns: Sequence[str], label: str, required: bool = True) -> Path | None:
    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(root.rglob(pattern))
    matches = sorted({path.resolve() for path in matches if path.is_file()})
    if not matches and not required:
        return None
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {label} below {root}, found {len(matches)}: {matches}")
    return matches[0]


def resolve_inputs(
    args: argparse.Namespace, *, include_mapped_chunks: bool = True
) -> dict[str, Path | None]:
    playback_dir = args.playback_dir.resolve()
    readfish_dir = args.readfish_dir.resolve()
    sequencing_summary = args.sequencing_summary.resolve() if args.sequencing_summary else find_one(
        playback_dir, ["sequencing_summary*.txt", "sequencing_summary*.tsv"], "sequencing summary"
    )
    readfish_tsv = args.readfish_tsv.resolve() if args.readfish_tsv else find_one(
        readfish_dir, ["*readfish*.tsv"], "readfish TSV"
    )
    readfish_log = args.readfish_log.resolve() if args.readfish_log else find_one(
        readfish_dir, ["*readfish*.log"], "readfish log", required=False
    )
    mapped_chunks_paf = None
    if include_mapped_chunks:
        mapped_chunks_paf = args.mapped_chunks_paf.resolve() if args.mapped_chunks_paf else find_one(
            readfish_dir, ["mapped_chunks*.paf"], "online minimap PAF", required=False
        )
    channels_toml = args.channels_toml.resolve() if args.channels_toml else find_one(
        playback_dir, ["channels.toml"], "Readfish channel map", required=False
    )
    paths = {
        "playback_dir": sequencing_summary.parent,
        "readfish_dir": readfish_tsv.parent,
        "sequencing_summary": sequencing_summary,
        "readfish_tsv": readfish_tsv,
        "readfish_log": readfish_log,
        "mapped_chunks_paf": mapped_chunks_paf,
        "channels_toml": channels_toml,
        "truth_reference": args.truth_reference.resolve(),
        "output_dir": args.output_dir.resolve(),
    }
    for label in ("playback_dir", "readfish_dir", "sequencing_summary", "readfish_tsv", "truth_reference"):
        path = paths[label]
        if path is None or not path.exists():
            raise FileNotFoundError(f"Missing {label}: {path}")
    return paths


def slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_") or "unknown"


def safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den and not pd.isna(den) else math.nan


def validate_analysis_args(args: argparse.Namespace) -> None:
    if args.mapq_min < 0:
        raise ValueError("--mapq-min must be non-negative")
    if args.time_bin_seconds <= 0:
        raise ValueError("--time-bin-seconds must be greater than zero")
    if args.control_target_pseudocount <= 0:
        raise ValueError("--control-target-pseudocount must be greater than zero")


def parse_fasta_lengths(reference_path: Path) -> tuple[dict[str, int], dict[str, str]]:
    lengths: dict[str, int] = {}
    species_by_contig: dict[str, str] = {}
    if SeqIO is not None:
        for record in SeqIO.parse(str(reference_path), "fasta"):
            header = record.description
            species = header.split('species="')[1].split('"')[0] if 'species="' in header else record.id
            lengths[record.id] = len(record.seq)
            species_by_contig[record.id] = species
        return lengths, species_by_contig
    current: str | None = None
    header = ""
    sequence_parts: list[str] = []
    with reference_path.open() as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if current is not None:
                    lengths[current] = len("".join(sequence_parts))
                    species_by_contig[current] = header.split('species="')[1].split('"')[0] if 'species="' in header else current
                header = line[1:]
                current = header.split()[0]
                sequence_parts = []
            else:
                sequence_parts.append(line.strip())
    if current is not None:
        lengths[current] = len("".join(sequence_parts))
        species_by_contig[current] = header.split('species="')[1].split('"')[0] if 'species="' in header else current
    return lengths, species_by_contig


def iter_fastq_records(path: Path) -> Iterator[dict[str, object]]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as handle:
        if SeqIO is not None:
            for record in SeqIO.parse(handle, "fastq"):
                qualities = record.letter_annotations.get("phred_quality", [])
                yield {
                    "read_id": record.id,
                    "sequence": str(record.seq),
                    "avg_qscore": float(np.mean(qualities)) if qualities else math.nan,
                }
            return
        while True:
            header = handle.readline().rstrip("\n")
            if not header:
                break
            sequence = handle.readline().rstrip("\n")
            handle.readline()
            quality = handle.readline().rstrip("\n")
            qualities = [ord(char) - 33 for char in quality]
            yield {
                "read_id": header[1:].split()[0],
                "sequence": sequence,
                "avg_qscore": float(np.mean(qualities)) if qualities else math.nan,
            }


def read_sequences(playback_dir: Path) -> pd.DataFrame:
    fastq_files: list[Path] = []
    for root_name in ("fastq_pass", "fastq_fail"):
        root = playback_dir / root_name
        fastq_files.extend(root.glob("**/*.fastq.gz"))
        fastq_files.extend(root.glob("**/*.fastq"))
    fastq_files = sorted(set(fastq_files))
    if not fastq_files:
        raise FileNotFoundError(f"No FASTQ files found below {playback_dir}")
    rows: list[dict[str, object]] = []
    for path in fastq_files:
        barcode_match = re.search(r"barcode\d+|unclassified", str(path))
        pass_fail = "pass" if "fastq_pass" in path.parts else "fail"
        for record in iter_fastq_records(path):
            rows.append(
                {
                    **record,
                    "fastq_file": path.name,
                    "fastq_path": str(path),
                    "fastq_pass_fail": pass_fail,
                    "barcode_from_path": barcode_match.group(0) if barcode_match else None,
                }
            )
    return pd.DataFrame(rows)


def read_online_paf_hits(path: Path) -> pd.DataFrame:
    """Collect online minimap reference contigs for optional audit output."""
    hits: dict[str, set[str]] = defaultdict(set)
    with path.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 12:
                raise ValueError(f"Malformed PAF line {line_number} in {path}")
            read_id, target_name = fields[0], fields[5]
            if target_name != "*":
                hits[read_id].add(target_name)
    return pd.DataFrame(
        {
            "read_id": list(hits),
            "classifier_hit_contigs": [";".join(sorted(hits[read_id])) for read_id in hits],
        }
    )


def collapse_readfish_per_read(readfish: pd.DataFrame, adaptive_condition: str, adaptive_label: str) -> pd.DataFrame:
    data = readfish.sort_values(["client_iteration", "read_in_loop"]).copy()
    data["_is_target_map"] = data["mode"].isin(MINIMAP_TARGET_MODES)
    data["_is_non_target_map"] = data["mode"].isin(MINIMAP_NON_TARGET_MODES)
    data["_is_classified_minimap"] = data["mode"].isin(MINIMAP_CLASSIFIED_MODES)
    data["_is_control"] = data["mode"].eq("control_region") | data["decision_stage"].eq("control_region")
    data["_is_above_max_chunks"] = data["mode"].eq("above_max_chunks")
    grouped = data.groupby("read_id", sort=False)
    first = grouped.first().add_prefix("first_")
    last = grouped.last().add_prefix("last_")
    # Preserve the final genuine minimap classification separately from the
    # final policy state.  A read can have one or more ``no_map`` calls and
    # later finish in ``above_max_chunks``; the latter is a timeout policy
    # state, not a new classifier prediction.
    classified_rows = data[data["_is_classified_minimap"]]
    last_classifier = (
        classified_rows.groupby("read_id", sort=False).last().add_prefix("last_classifier_")
    )
    aggregate = grouped.agg(
        n_chunks_seen=("counter", "max"),
        n_log_rows=("read_id", "size"),
        max_chunk_seq_len=("seq_len", "max"),
        any_minimap_target=("_is_target_map", "max"),
        any_minimap_non_target=("_is_non_target_map", "max"),
        any_minimap_classified=("_is_classified_minimap", "max"),
        any_control=("_is_control", "max"),
        any_above_max_chunks=("_is_above_max_chunks", "max"),
        mean_decision_time=("decision_time", "mean"),
        max_decision_time=("decision_time", "max"),
    )
    per_read = aggregate.join(first).join(last).join(last_classifier, how="left").reset_index()
    per_read["logged_condition"] = per_read["last_condition"]
    per_read["analysis_condition"] = per_read["logged_condition"].replace({adaptive_condition: adaptive_label})
    per_read["final_mode"] = per_read["last_mode"]
    per_read["final_action"] = per_read["last_decision"]
    per_read["final_decision_stage"] = per_read["last_decision_stage"].fillna("minimap_only")
    per_read["classifier_mode"] = per_read["last_classifier_mode"]
    per_read["classifier_action_at_call"] = per_read["last_classifier_decision"]
    per_read["classifier_decision_stage"] = per_read["last_classifier_decision_stage"]
    per_read["classifier_followed_by_timeout"] = (
        per_read["classifier_mode"].notna() & per_read["final_mode"].eq("above_max_chunks")
    )
    per_read["classifier_pred_viral"] = np.where(
        per_read["classifier_mode"].isin(MINIMAP_TARGET_MODES),
        True,
        np.where(per_read["classifier_mode"].isin(MINIMAP_NON_TARGET_MODES), False, np.nan),
    )
    # Backwards-compatible alias; unlike the old implementation this retains
    # the last no_map prediction when the final policy mode is above_max_chunks.
    per_read["readfish_pred_viral"] = per_read["classifier_pred_viral"]
    return per_read


def fixed_channel_conditions(
    readfish: pd.DataFrame,
    adaptive_condition: str,
    adaptive_label: str,
    channels_toml: Path | None = None,
) -> dict[int, str]:
    """Return fixed conditions, preferring the complete generated channel map.

    The per-read TSV may omit a configured channel when no read from that
    channel reaches Readfish. The generated ``channels.toml`` remains the
    authoritative record for all channels; observed TSV values are retained as
    a consistency check.
    """
    observed: dict[int, set[str]] = defaultdict(set)
    for channel, condition in readfish[["channel", "condition"]].dropna().itertuples(index=False):
        observed[int(channel)].add(str(condition))
    conflicts = {channel: values for channel, values in observed.items() if len(values) != 1}
    if conflicts:
        raise ValueError(f"Channels have conflicting readfish conditions: {conflicts}")
    observed_mapping: dict[int, str] = {}
    for channel, values in observed.items():
        condition = next(iter(values))
        observed_mapping[channel] = "control" if condition == "control" else (adaptive_label if condition == adaptive_condition else condition)

    mapping = observed_mapping.copy()
    if channels_toml is not None:
        parsed = tomllib.loads(channels_toml.read_text(encoding="utf-8"))
        configured: dict[int, str] = {}
        for entry in parsed.get("conditions", {}).values():
            condition = str(entry.get("name", ""))
            label = "control" if condition == "control" else (
                adaptive_label if condition == adaptive_condition else condition
            )
            for raw_channel in entry.get("channels", []):
                channel = int(raw_channel)
                if channel in configured and configured[channel] != label:
                    raise ValueError(
                        f"Channel {channel} has conflicting conditions in {channels_toml}"
                    )
                configured[channel] = label
        disagreements = {
            channel: (configured[channel], observed_label)
            for channel, observed_label in observed_mapping.items()
            if channel in configured and configured[channel] != observed_label
        }
        if disagreements:
            raise ValueError(
                f"Readfish TSV conditions disagree with {channels_toml}: {disagreements}"
            )
        if configured:
            mapping = configured
    if "control" not in mapping.values() or adaptive_label not in mapping.values():
        raise ValueError(f"Could not identify both control and {adaptive_condition!r} channel groups")
    return mapping


def align_truth(data: pd.DataFrame, reference_path: Path, preset: str) -> pd.DataFrame:
    if mp is None:
        raise RuntimeError("mappy is required to build the post-hoc truth cache")
    _lengths, species_by_contig = parse_fasta_lengths(reference_path)
    aligner = mp.Aligner(str(reference_path), preset=preset)
    if not aligner:
        raise RuntimeError(f"Could not initialise mappy with {reference_path}")
    rows: list[dict[str, object]] = []
    for row in data[["read_id", "sequence"]].itertuples(index=False):
        sequence = "" if pd.isna(row.sequence) else str(row.sequence)
        best = None
        best_score = (-1, -1)
        if sequence:
            for hit in aligner.map(sequence):
                score = (int(getattr(hit, "mapq", 0) or 0), int(getattr(hit, "blen", 0) or 0))
                if score > best_score:
                    best, best_score = hit, score
        if best is None:
            rows.append(
                {
                    "read_id": row.read_id,
                    "ref_name": np.nan,
                    "species": "unknown",
                    "truth_start": np.nan,
                    "truth_end": np.nan,
                    "truth_strand": np.nan,
                    "truth_mapq": 0,
                    "truth_aln_len": 0,
                    "truth_cigar": np.nan,
                    "match_status": "unmapped",
                }
            )
        else:
            rows.append(
                {
                    "read_id": row.read_id,
                    "ref_name": best.ctg,
                    "species": species_by_contig.get(best.ctg, best.ctg),
                    "truth_start": int(best.r_st),
                    "truth_end": int(best.r_en),
                    "truth_strand": int(best.strand),
                    "truth_mapq": int(getattr(best, "mapq", 0) or 0),
                    "truth_aln_len": int(getattr(best, "blen", 0) or 0),
                    "truth_cigar": getattr(best, "cigar_str", np.nan),
                    "match_status": "mapped",
                }
            )
    return data.merge(pd.DataFrame(rows), on="read_id", how="left")


def load_or_build_merged(
    args: argparse.Namespace,
    paths: dict[str, Path | None],
    seq_summary: pd.DataFrame,
    readfish_per_read: pd.DataFrame,
    channel_conditions: dict[int, str],
) -> tuple[pd.DataFrame, Path]:
    table_root = Path(paths["output_dir"]) / "tables"
    table_root.mkdir(parents=True, exist_ok=True)
    default_cache = table_root / "minimap_only_merged_posthoc_truth.csv"
    if args.truth_cache:
        cache = args.truth_cache.resolve()
    elif default_cache.exists():
        cache = default_cache
    else:
        legacy_caches = sorted(table_root.glob("*merged_posthoc_truth.csv"))
        cache = legacy_caches[0] if len(legacy_caches) == 1 else default_cache
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists() and not args.rebuild_truth_cache:
        merged = pd.read_csv(cache, low_memory=False)
    else:
        sequence_data = read_sequences(Path(paths["playback_dir"]))
        merged = seq_summary.merge(sequence_data, on="read_id", how="left")
        merged = merged.merge(readfish_per_read, on="read_id", how="left")
        merged = align_truth(merged, Path(paths["truth_reference"]), args.truth_minimap_preset)
        merged.to_csv(cache, index=False)
    # Truth caches can pre-date the separation of classifier calls from final
    # policy states. Refresh these small readfish-derived fields without
    # forcing an expensive FASTQ realignment.
    refreshed_fields = [
        "classifier_mode",
        "classifier_action_at_call",
        "classifier_decision_stage",
        "classifier_followed_by_timeout",
        "classifier_pred_viral",
        "readfish_pred_viral",
        "classifier_hit_contigs",
    ]
    refresh = readfish_per_read[["read_id", *refreshed_fields]].copy()
    merged = merged.drop(columns=[column for column in refreshed_fields if column in merged.columns])
    merged = merged.merge(refresh, on="read_id", how="left")
    required = {"read_id", "channel", "barcode_arrangement", "sequence_length_template", "start_time", "species", "truth_mapq", "match_status"}
    missing = required - set(merged.columns)
    if missing:
        raise ValueError(f"Truth cache is missing required columns: {sorted(missing)}")
    merged["fixed_condition"] = pd.to_numeric(merged["channel"], errors="coerce").map(channel_conditions)
    unassigned = merged["fixed_condition"].isna()
    if unassigned.any():
        channels = sorted(pd.to_numeric(merged.loc[unassigned, "channel"], errors="coerce").dropna().astype(int).unique())
        raise ValueError(f"{int(unassigned.sum())} reads could not be assigned by fixed channel condition; channels={channels}")
    merged["adaptive_or_control"] = merged["fixed_condition"].where(
        merged["fixed_condition"].isin([args.adaptive_label, "control"]), "unknown"
    )
    merged["start_time_min"] = pd.to_numeric(merged["start_time"], errors="coerce") / 60.0
    merged["sequence_length_template"] = pd.to_numeric(merged["sequence_length_template"], errors="coerce").fillna(0)
    merged["truth_mapq"] = pd.to_numeric(merged["truth_mapq"], errors="coerce").fillna(0)
    return merged, cache


def cumulative_aef_and_coverage(
    barcode_data: pd.DataFrame,
    target_species: str,
    target_reference_bases: int,
    adaptive_label: str,
    mapq_min: int,
    time_bin_seconds: float,
    pseudocount: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data = barcode_data[barcode_data["adaptive_or_control"].isin([adaptive_label, "control"])].copy()
    if data.empty:
        raise ValueError("No reads were assigned to adaptive/control channels")
    data["is_target"] = data["species"].eq(target_species) & data["truth_mapq"].ge(mapq_min)
    data["target_bases"] = data["sequence_length_template"] * data["is_target"].astype(int)
    data["time_bin_sec"] = (np.floor(data["start_time"] / time_bin_seconds).astype(int) + 1) * time_bin_seconds
    max_bin = int(data["time_bin_sec"].max() // time_bin_seconds)
    bin_ends = np.arange(1, max_bin + 1, dtype=float) * time_bin_seconds
    conditions = [adaptive_label, "control"]

    summed = data.groupby(["adaptive_or_control", "time_bin_sec"])[["sequence_length_template", "target_bases"]].sum()
    index = pd.MultiIndex.from_product([conditions, bin_ends], names=["adaptive_or_control", "time_bin_sec"])
    summed = summed.reindex(index, fill_value=0).groupby(level=0).cumsum().reset_index()
    summed = summed.rename(columns={"sequence_length_template": "total_bases"})
    summed["target_fraction"] = summed["target_bases"] / summed["total_bases"].replace(0, np.nan)
    summed["depth_equivalent_coverage"] = summed["target_bases"] / target_reference_bases
    summed["time_bin_min"] = summed["time_bin_sec"] / 60.0

    wide = summed.pivot(index="time_bin_sec", columns="adaptive_or_control", values=["total_bases", "target_bases", "target_fraction"])
    wide.columns = [f"{condition}_{metric}" for metric, condition in wide.columns]
    aef = wide.reset_index()
    aef["time_bin_min"] = aef["time_bin_sec"] / 60.0
    control_target = aef["control_target_bases"]
    control_total = aef["control_total_bases"]
    aef["control_used_pseudocount"] = ((control_target == 0) & (control_total > 0)).astype(int)
    adjusted_control_target = control_target.where(control_target > 0, np.where(control_total > 0, pseudocount, np.nan))
    aef["control_adjusted_target_bases"] = adjusted_control_target
    aef["control_target_fraction"] = adjusted_control_target / control_total.replace(0, np.nan)
    aef[f"{adaptive_label}_target_fraction"] = aef[f"{adaptive_label}_target_bases"] / aef[f"{adaptive_label}_total_bases"].replace(0, np.nan)
    aef["AEF"] = aef[f"{adaptive_label}_target_fraction"] / aef["control_target_fraction"].replace(0, np.nan)
    aef["log2_AEF"] = np.nan
    positive_aef = aef["AEF"].gt(0)
    aef.loc[positive_aef, "log2_AEF"] = np.log2(aef.loc[positive_aef, "AEF"])
    aef["target_species"] = target_species
    aef["mapq_min"] = mapq_min
    aef["formula"] = "(adaptive_target_bases/adaptive_total_bases)/(control_target_bases/control_total_bases)"
    return aef, summed, data[data["is_target"]].copy()


POLICY_OUTCOME_ORDER = ["accepted", "rejection_requested", "continue_unresolved", "no_recorded_action", "other_action"]
OBSERVED_OUTCOME_ORDER = ["completed", "unblock_observed", "other_end_reason"]


def add_decision_views(
    data: pd.DataFrame,
    target_species: str,
    mapq_min: int,
) -> pd.DataFrame:
    """Keep classifier, policy, and observed read outcomes as separate views.

    ``truth_viral`` is positive for a MAPQ-filtered post-hoc mapping to the
    combined viral reference. ``truth_target`` remains available for the
    species-specific AEF summary. Policy and observed outcomes remain
    categorical.
    """
    result = data.copy()
    result["truth_viral"] = (
        result["match_status"].eq("mapped") & result["truth_mapq"].ge(mapq_min)
    )
    result["truth_target"] = (
        result["match_status"].eq("mapped")
        & result["truth_mapq"].ge(mapq_min)
        & result["species"].eq(target_species)
    )
    result["policy_action"] = result["final_action"].fillna("no_action")
    result["policy_outcome"] = result["policy_action"].map(
        {
            "stop_receiving": "accepted",
            "unblock": "rejection_requested",
            "proceed": "continue_unresolved",
            "no_action": "no_recorded_action",
        }
    ).fillna("other_action")
    result["observed_outcome"] = np.select(
        [
            result["end_reason"].eq("signal_positive"),
            result["end_reason"].eq("data_service_unblock_mux_change"),
        ],
        ["completed", "unblock_observed"],
        default="other_end_reason",
    )
    result["has_terminal_policy_action"] = result["policy_outcome"].isin(["accepted", "rejection_requested"])
    result["has_classifier_call"] = result["classifier_pred_viral"].notna()
    return result


def _one_confusion(
    group: pd.DataFrame,
    name: str,
    prediction_column: str,
    truth_column: str = "truth_viral",
) -> dict[str, object]:
    truth = group[truth_column].astype(bool)
    pred = group[prediction_column].astype(bool)
    tp = int((truth & pred).sum())
    tn = int((~truth & ~pred).sum())
    fp = int((~truth & pred).sum())
    fn = int((truth & ~pred).sum())
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    f1 = safe_div(2 * precision * recall, precision + recall) if not (pd.isna(precision) or pd.isna(recall)) else math.nan
    return {
        "run": name,
        "n": len(group),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "F1-score": f1,
        "Accuracy": safe_div(tp + tn, len(group)),
    }


def classifier_call_confusion_metrics(data: pd.DataFrame, label: str) -> pd.DataFrame:
    """Viral/non-viral metrics for reads with a genuine online mapper call."""
    classified = data[data["classifier_pred_viral"].notna()].copy()
    columns = ["run", "n", "TN", "FP", "FN", "TP", "Precision", "Recall", "Specificity", "F1-score", "Accuracy"]
    if classified.empty:
        return pd.DataFrame(columns=columns)
    classified["classifier_pred_viral"] = classified["classifier_pred_viral"].astype(bool)
    rows = [_one_confusion(classified, f"{label} viral/non-viral last minimap call per read", "classifier_pred_viral")]
    rows.extend(
        _one_confusion(group, f"Classifier mode: {mode}", "classifier_pred_viral")
        for mode, group in classified.groupby("classifier_mode")
    )
    return pd.DataFrame(rows, columns=columns)


def observed_outcome_confusion_metrics(data: pd.DataFrame, label: str) -> pd.DataFrame:
    """Notebook-compatible viral/non-viral outcome metric.

    As in ``data_analysis_playback.ipynb``, natural ``signal_positive``
    completion is predicted positive and observed unblock/mux change is
    predicted negative. Other end reasons are excluded.
    """
    observed = data[data["observed_outcome"].isin(["completed", "unblock_observed"])].copy()
    columns = ["run", "n", "TN", "FP", "FN", "TP", "Precision", "Recall", "Specificity", "F1-score", "Accuracy"]
    if observed.empty:
        return pd.DataFrame(columns=columns)
    observed["observed_pred_viral"] = observed["observed_outcome"].eq("completed")
    return pd.DataFrame(
        [_one_confusion(observed, f"{label} observed final outcome", "observed_pred_viral")],
        columns=columns,
    )


def categorical_truth_counts(data: pd.DataFrame, category: str, order: Sequence[str]) -> pd.DataFrame:
    matrix = pd.crosstab(data["truth_viral"].astype(bool), data[category]).reindex(
        index=[False, True], columns=list(order), fill_value=0
    )
    matrix.index = ["Non-viral", "Viral"]
    return matrix


def save_figure(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_classifier_call_confusion_matrix(
    classified: pd.DataFrame,
    title: str,
    output_path: Path,
) -> None:
    """Plot barcode-level viral/non-viral truth and online prediction."""
    classified = classified[classified["classifier_pred_viral"].notna()].copy()
    if classified.empty:
        return
    matrix = pd.crosstab(
        classified["truth_viral"].astype(bool),
        classified["classifier_pred_viral"].astype(bool),
    ).reindex(index=[False, True], columns=[False, True], fill_value=0)
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-viral", "Viral"],
        yticklabels=["Non-viral", "Viral"],
    )
    plt.title(f"{title}\nLast minimap call per read (n={len(classified):,})")
    plt.xlabel("Classifier prediction")
    plt.ylabel("Post-hoc truth")
    save_figure(output_path)


def plot_barcode_decision_views(
    data: pd.DataFrame,
    classifier_metrics: pd.DataFrame,
    barcode: str,
    plot_dir: Path,
) -> None:
    plot_classifier_call_confusion_matrix(
        data,
        f"Minimap Classifier — {barcode} — Viral vs Non-viral",
        plot_dir / "confusion_matrix_classifier_last_call_viral_vs_nonviral.png",
    )

    classified = data[data["classifier_pred_viral"].notna()].copy()
    if not classified.empty:
        ordered = classified.sort_values("start_time").copy()
        ordered["tp_read"] = (
            ordered["truth_viral"].astype(bool)
            & ordered["classifier_pred_viral"].astype(bool)
        )
        ordered["tp_cum"] = ordered["tp_read"].cumsum()
        ordered["true_viral_cum"] = ordered["truth_viral"].astype(bool).cumsum()
        ordered["tp_bases_cum"] = (
            ordered["tp_read"] * ordered["sequence_length_template"]
        ).cumsum()
        ordered["true_viral_bases_cum"] = (
            ordered["truth_viral"].astype(bool) * ordered["sequence_length_template"]
        ).cumsum()
        ordered["correct_predicted_viral_read_pct"] = (
            100 * ordered["tp_cum"] / ordered["true_viral_cum"].replace(0, np.nan)
        )
        ordered["correct_predicted_viral_base_pct"] = (
            100
            * ordered["tp_bases_cum"]
            / ordered["true_viral_bases_cum"].replace(0, np.nan)
        )
        plt.figure(figsize=(11, 5))
        sns.lineplot(
            data=ordered,
            x="start_time_min",
            y="correct_predicted_viral_read_pct",
            label="Reads",
        )
        sns.lineplot(
            data=ordered,
            x="start_time_min",
            y="correct_predicted_viral_base_pct",
            label="Bases",
        )
        plt.title(
            f"Minimap-only Viral Recovery Over Time — {barcode}\n"
            "Reads with a genuine classifier call only"
        )
        plt.xlabel("Experiment time (min)")
        plt.ylabel("Cumulative true viral recovered (%)")
        plt.ylim(0, 105)
        save_figure(plot_dir / "correct_predicted_viral_through_time.png")

    if not classifier_metrics.empty:
        metric_columns = ["Precision", "Recall", "Specificity", "F1-score", "Accuracy"]
        plot_metrics = classifier_metrics.iloc[[0]].melt(
            id_vars=["run"],
            value_vars=metric_columns,
            var_name="metric",
            value_name="value",
        )
        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.bar(
            plot_metrics["metric"],
            plot_metrics["value"],
            color=sns.color_palette("colorblind", n_colors=len(plot_metrics)),
        )
        for bar, value in zip(bars, plot_metrics["value"]):
            if pd.notna(value):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.015,
                    f"{value * 100:.1f}%",
                    ha="center",
                    fontweight="bold",
                )
        ax.set_ylim(0, 1.12)
        n_classified = int(classifier_metrics.iloc[0]["n"])
        ax.set_title(
            f"Minimap-only Classifier Performance — {barcode}\n"
            f"Genuine classifier calls only (n={n_classified:,})"
        )
        ax.set_ylabel("Metric value")
        save_figure(plot_dir / "performance_metrics_comparison.png")

    observed = data[data["observed_outcome"].isin(["completed", "unblock_observed"])].copy()
    if not observed.empty:
        observed["observed_pred_viral"] = observed["observed_outcome"].eq("completed")
        matrix = pd.crosstab(
            observed["truth_viral"].astype(bool), observed["observed_pred_viral"].astype(bool)
        ).reindex(index=[False, True], columns=[False, True], fill_value=0)
        plt.figure(figsize=(5.5, 4.5))
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Reds",
            xticklabels=["Unblock observed", "Completed"],
            yticklabels=["Non-viral", "Viral"],
        )
        plt.title(
            f"Observed Outcome — {barcode} — Viral vs Non-viral\n"
            f"Completed vs unblock observed (n={len(observed):,})"
        )
        plt.xlabel("Observed outcome")
        plt.ylabel("Post-hoc truth")
        save_figure(plot_dir / "confusion_matrix_observed_outcome_viral_vs_nonviral.png")

    for category, order, title, filename in [
        (
            "policy_outcome",
            POLICY_OUTCOME_ORDER,
            "Issued Readfish Policy Action",
            "policy_action_by_viral_truth.png",
        ),
        (
            "observed_outcome",
            OBSERVED_OUTCOME_ORDER,
            "Observed Sequencing End Reason",
            "observed_outcome_by_viral_truth.png",
        ),
    ]:
        matrix = categorical_truth_counts(data, category, order)
        plt.figure(figsize=(max(7, 1.5 * len(order)), 4.5))
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues")
        plt.title(f"{title} — {barcode}\nViral vs non-viral, all adaptive reads (n={len(data):,})")
        plt.xlabel(title)
        plt.ylabel("Post-hoc truth")
        plt.xticks(rotation=25, ha="right")
        save_figure(plot_dir / filename)


def plot_barcode_diagnostics(
    barcode_data: pd.DataFrame,
    chunk_data: pd.DataFrame,
    barcode: str,
    plot_dir: Path,
) -> None:
    lengths = barcode_data[barcode_data["sequence_length_template"].gt(0)].copy()
    if not lengths.empty:
        upper = lengths["sequence_length_template"].quantile(0.995)
        plot_data = lengths[lengths["sequence_length_template"].le(upper)]
        plt.figure(figsize=(12, 6))
        sns.histplot(data=plot_data, x="sequence_length_template", hue="adaptive_or_control", bins=120, element="step", common_norm=False)
        plt.title(f"Read Length Distribution — {barcode}")
        plt.xlabel("Final read length (bp)")
        plt.ylabel("Read count")
        save_figure(plot_dir / "read_length_distribution.png")

        by_reason = plot_data[plot_data["end_reason"].isin(["signal_positive", "data_service_unblock_mux_change"])]
        if not by_reason.empty:
            plt.figure(figsize=(12, 6))
            sns.histplot(data=by_reason, x="sequence_length_template", hue="end_reason", bins=120, element="step", common_norm=False)
            plt.title(f"Read Length Distribution By End Reason — {barcode}")
            plt.xlabel("Final read length (bp)")
            plt.ylabel("Read count")
            save_figure(plot_dir / "read_length_distribution_by_end_reason.png")

    if not chunk_data.empty:
        plt.figure(figsize=(12, 6))
        sns.histplot(data=chunk_data[chunk_data["seq_len"].notna()], x="seq_len", hue="mode", bins=120, element="step", common_norm=False)
        plt.title(f"Readfish Chunk Length Distribution — {barcode}")
        plt.xlabel("Chunk sequence length reported by readfish (bp)")
        plt.ylabel("Chunk count")
        save_figure(plot_dir / "chunk_length_distribution_by_mode.png")

    if not chunk_data.empty:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f"Minimap-Only Diagnostics — {barcode}", fontsize=15)
        sns.countplot(data=chunk_data, y="mode", order=chunk_data["mode"].value_counts().index, ax=axes[0, 0])
        axes[0, 0].set_title("Readfish Chunk Modes")
        sns.countplot(data=chunk_data, y="decision", order=chunk_data["decision"].value_counts().index, ax=axes[0, 1])
        axes[0, 1].set_title("Readfish Decisions")
        sns.histplot(data=chunk_data[chunk_data["decision_time"].notna()], x="decision_time", bins=80, ax=axes[1, 0])
        axes[1, 0].set_title("Per-Chunk Decision Time")
        sns.histplot(data=chunk_data[chunk_data["seq_len"].notna()], x="seq_len", hue="mode", bins=80, element="step", common_norm=False, ax=axes[1, 1])
        axes[1, 1].set_title("Chunk Length By Minimap Mode")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(plot_dir / "minimap_only_diagnostics.png", dpi=200)
        plt.close()


def plot_target_outputs(
    aef: pd.DataFrame,
    coverage: pd.DataFrame,
    barcode: str,
    target_species: str,
    adaptive_label: str,
    plot_dir: Path,
    plot_pseudocount_aef: bool,
) -> None:
    plt.figure(figsize=(11, 5))
    for condition, group in coverage.groupby("adaptive_or_control", sort=False):
        label = "Control" if condition == "control" else "Minimap-only adaptive"
        plt.plot(group["time_bin_min"], group["depth_equivalent_coverage"], label=label)
    plt.title(f"Depth-Equivalent Viral Coverage\nBarcode: {barcode} | Target species: {target_species}")
    plt.xlabel("Experiment time (min)")
    plt.ylabel("Viral coverage")
    plt.legend()
    save_figure(plot_dir / f"depth_equivalent_coverage_{slug(target_species)}.png")

    plt.figure(figsize=(11, 5))
    valid = aef.dropna(subset=["AEF"]).copy()
    if not plot_pseudocount_aef:
        valid = valid[valid["control_used_pseudocount"].eq(0)].copy()
    if valid.empty:
        plt.text(0.5, 0.5, "AEF unavailable: no observed control target bases", ha="center", va="center")
    else:
        plt.plot(valid["time_bin_min"], valid["AEF"])
        plt.axhline(1.0, color="grey", linestyle="--", linewidth=1)
        final = valid.iloc[-1]
        plt.scatter([final["time_bin_min"]], [final["AEF"]], color="red", zorder=5)
        plt.annotate(f"{final['AEF']:.2f}", (final["time_bin_min"], final["AEF"]), xytext=(8, 0), textcoords="offset points")
    plt.title(f"Target-Fraction AEF: Minimap-Only Adaptive vs Control\nBarcode: {barcode} | Target species: {target_species}")
    plt.xlabel("Experiment time (min)")
    plt.ylabel("AEF")
    save_figure(plot_dir / f"absolute_enrichment_factor_{slug(target_species)}.png")


def parse_batch_timing(log_path: Path | None) -> pd.DataFrame:
    if log_path is None:
        return pd.DataFrame()
    pattern = re.compile(
        r"Batch timing: reads=(?P<reads>\d+) control=(?P<control>\d+) analysis=(?P<analysis>\d+) "
        r"chunks=(?P<chunks>[0-9.]+)s basecall=(?P<basecall>[0-9.]+)s split=(?P<split>[0-9.]+)s "
        r"map=(?P<map>[0-9.]+)s control=(?P<control_time>[0-9.]+)s decision=(?P<decision>[0-9.]+)s "
        r"actions=(?P<actions>[0-9.]+)s total=(?P<total>[0-9.]+)s"
    )
    rows: list[dict[str, object]] = []
    for line in log_path.read_text(errors="replace").splitlines():
        match = pattern.search(line)
        if not match:
            continue
        row: dict[str, object] = match.groupdict()
        for key in ("reads", "control", "analysis"):
            row[key] = int(row[key])
        for key in ("chunks", "basecall", "split", "map", "control_time", "decision", "actions", "total"):
            row[key] = float(row[key])
        rows.append(row)
    result = pd.DataFrame(rows)
    if not result.empty:
        result["loop_index"] = np.arange(1, len(result) + 1)
        result["map_per_analysis_read"] = result["map"] / result["analysis"].replace(0, np.nan)
    return result


def batch_timing_plot_components(
    batch: pd.DataFrame, mapper_label: str
) -> list[tuple[str, str]]:
    """Return accurate timing labels for legacy and current Readfish logs."""
    legacy_lazy_basecall = (
        batch["basecall"].max() <= 0.001
        and batch["split"].median() > 0.05
    )
    if legacy_lazy_basecall:
        caller_components = [
            ("split", "Dorado basecalling + partition (legacy split field)")
        ]
    else:
        caller_components = [
            ("basecall", "Dorado basecalling"),
            ("split", "control/analysis partition"),
        ]
    return [("total", "total"), *caller_components, ("map", mapper_label)]


def plot_run_timing(batch: pd.DataFrame, plot_dir: Path) -> None:
    if batch.empty:
        return
    plt.figure(figsize=(11, 5))
    sns.histplot(batch["total"], bins=80, kde=True)
    plt.axvline(0.8, color="red", linestyle="--", label="0.8 s slow-batch threshold")
    plt.title("Readfish Loop Total Time Distribution")
    plt.xlabel("Loop total time (s)")
    plt.legend()
    save_figure(plot_dir / "readfish_loop_time_distribution.png")

    plt.figure(figsize=(11, 5))
    plot_components = batch_timing_plot_components(batch, "mapper/Minimap-only")
    for column, label in plot_components:
        sns.lineplot(data=batch, x="loop_index", y=column, label=label)
    plt.axhline(0.8, color="red", linestyle="--", label="0.8 s threshold")
    plt.title("Readfish Loop Timing Through Run")
    plt.xlabel("Readfish loop index")
    plt.ylabel("Time (s)")
    save_figure(plot_dir / "readfish_loop_timing_through_run.png")

    caller_component_columns = [
        column for column, _label in plot_components if column not in {"total", "map"}
    ]
    timing_long = batch.melt(
        id_vars=["loop_index"],
        value_vars=[
            *caller_component_columns,
            "map", "control_time", "decision", "actions", "total",
        ],
        var_name="component",
        value_name="seconds",
    )
    timing_long["component"] = timing_long["component"].replace(dict(plot_components))
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=timing_long, x="component", y="seconds", showfliers=False)
    plt.xticks(rotation=35, ha="right")
    plt.title("Minimap-Only Readfish Timing Components")
    plt.ylabel("Seconds per readfish loop")
    save_figure(plot_dir / "minimap_only_timing_components.png")

    plt.figure(figsize=(11, 5))
    sns.scatterplot(data=batch, x="analysis", y="map", alpha=0.45, s=18)
    sns.regplot(data=batch, x="analysis", y="map", scatter=False, color="red", ci=None)
    plt.title("Analysis Reads vs Minimap Mapping Time")
    plt.xlabel("Analysis reads in readfish loop")
    plt.ylabel("Minimap mapping time (s)")
    save_figure(plot_dir / "minimap_reads_vs_mapping_time.png")


def analyse_barcode(
    args: argparse.Namespace,
    full_merged: pd.DataFrame,
    readfish: pd.DataFrame,
    target_species: str,
    barcode: str,
    reference_lengths: dict[str, int],
    species_by_contig: dict[str, str],
    plot_root: Path,
    table_root: Path,
    write_barcode_decision_outputs: bool,
) -> None:
    barcode_data = full_merged[full_merged["barcode_arrangement"].eq(barcode)].copy()
    if barcode_data.empty:
        raise ValueError(f"No sequencing-summary reads found for {barcode}")
    barcode_reads = set(barcode_data["read_id"])
    chunk_data = readfish[readfish["read_id"].isin(barcode_reads)].copy()
    barcode_plot_dir = plot_root / barcode
    barcode_table_dir = table_root / barcode
    target_plot_dir = barcode_plot_dir / slug(target_species)
    target_table_dir = barcode_table_dir / slug(target_species)
    for directory in (barcode_plot_dir, barcode_table_dir, target_plot_dir, target_table_dir):
        directory.mkdir(parents=True, exist_ok=True)

    target_reference_bases = sum(
        length for contig, length in reference_lengths.items() if species_by_contig.get(contig, contig) == target_species
    )
    if target_reference_bases <= 0:
        available = sorted(set(species_by_contig.values()))
        raise ValueError(f"Target species {target_species!r} is absent from the truth reference. Available labels include: {available[:20]}")
    aef, coverage, target_reads = cumulative_aef_and_coverage(
        barcode_data=barcode_data,
        target_species=target_species,
        target_reference_bases=target_reference_bases,
        adaptive_label=args.adaptive_label,
        mapq_min=args.mapq_min,
        time_bin_seconds=args.time_bin_seconds,
        pseudocount=args.control_target_pseudocount,
    )
    decision_data = add_decision_views(
        barcode_data[barcode_data["fixed_condition"].eq(args.adaptive_label)].copy(),
        target_species=target_species,
        mapq_min=args.mapq_min,
    )
    species_slug = slug(target_species)
    classifier_metrics = classifier_call_confusion_metrics(decision_data, args.run_label)

    if write_barcode_decision_outputs:
        classifier_metrics.to_csv(
            barcode_table_dir / "classifier_last_call_metrics_viral_vs_nonviral.csv", index=False
        )
        observed_outcome_confusion_metrics(decision_data, args.run_label).to_csv(
            barcode_table_dir / "observed_outcome_metrics_viral_vs_nonviral.csv", index=False
        )
        categorical_truth_counts(decision_data, "policy_outcome", POLICY_OUTCOME_ORDER).to_csv(
            barcode_table_dir / "policy_action_by_viral_truth.csv"
        )
        categorical_truth_counts(decision_data, "observed_outcome", OBSERVED_OUTCOME_ORDER).to_csv(
            barcode_table_dir / "observed_outcome_by_viral_truth.csv"
        )
        pd.crosstab(
            decision_data["policy_outcome"], decision_data["observed_outcome"], margins=True
        ).to_csv(barcode_table_dir / "issued_action_vs_observed_outcome.csv")

    classifier_columns = [
        column for column in [
            "read_id", "channel", "barcode_arrangement", "fixed_condition", "adaptive_or_control",
            "start_time", "start_time_min", "end_reason", "sequence_length_template",
            "species", "truth_mapq", "truth_viral", "truth_target", "classifier_mode", "classifier_action_at_call",
            "classifier_decision_stage", "classifier_followed_by_timeout", "classifier_pred_viral",
            "classifier_hit_contigs",
            "final_mode", "final_action", "final_decision_stage", "policy_action", "policy_outcome",
            "observed_outcome", "has_terminal_policy_action", "has_classifier_call",
        ] if column in decision_data.columns
    ]
    if write_barcode_decision_outputs:
        decision_data[classifier_columns].to_csv(
            barcode_table_dir / "decision_audit_viral_vs_nonviral.csv", index=False
        )

    aef.to_csv(target_table_dir / f"absolute_enrichment_factor_{species_slug}.csv", index=False)
    coverage.to_csv(target_table_dir / f"viral_base_coverage_table_{species_slug}.csv", index=False)
    if args.write_target_reads:
        audit_columns = [
            column for column in [
                "read_id", "channel", "adaptive_or_control", "start_time", "start_time_min", "end_reason",
                "sequence_length_template", "ref_name", "species", "truth_mapq", "truth_aln_len", "time_bin_sec",
            ] if column in target_reads.columns
        ]
        target_reads[audit_columns].to_csv(target_table_dir / f"target_reads_{species_slug}.csv", index=False)

    summary = pd.DataFrame(
        [
            {"metric": "barcode_reads", "value": len(barcode_data)},
            {"metric": "adaptive_channels", "value": barcode_data.loc[barcode_data.fixed_condition.eq(args.adaptive_label), "channel"].nunique()},
            {"metric": "control_channels", "value": barcode_data.loc[barcode_data.fixed_condition.eq("control"), "channel"].nunique()},
            {"metric": "adaptive_reads", "value": len(decision_data)},
            {"metric": "viral_reads", "value": int(decision_data["truth_viral"].sum())},
            {"metric": "species_specific_target_reads", "value": int(decision_data["truth_target"].sum())},
            {"metric": "policy_accepted_reads", "value": int(decision_data["policy_outcome"].eq("accepted").sum())},
            {"metric": "policy_rejection_requested_reads", "value": int(decision_data["policy_outcome"].eq("rejection_requested").sum())},
            {"metric": "policy_continue_unresolved_reads", "value": int(decision_data["policy_outcome"].eq("continue_unresolved").sum())},
            {"metric": "policy_no_recorded_action_reads", "value": int(decision_data["policy_outcome"].eq("no_recorded_action").sum())},
            {"metric": "observed_completed_reads", "value": int(decision_data["observed_outcome"].eq("completed").sum())},
            {"metric": "observed_unblock_reads", "value": int(decision_data["observed_outcome"].eq("unblock_observed").sum())},
            {"metric": "classifier_call_reads", "value": int(decision_data["has_classifier_call"].sum())},
            {"metric": "classifier_calls_followed_by_timeout", "value": int(decision_data["classifier_followed_by_timeout"].eq(True).sum())},
            {"metric": "target_reference_bases", "value": target_reference_bases},
            {"metric": "mapq_min", "value": args.mapq_min},
            {"metric": "final_AEF", "value": aef["AEF"].dropna().iloc[-1] if aef["AEF"].notna().any() else math.nan},
            {"metric": "final_adaptive_total_bases", "value": aef[f"{args.adaptive_label}_total_bases"].iloc[-1]},
            {"metric": "final_adaptive_target_bases", "value": aef[f"{args.adaptive_label}_target_bases"].iloc[-1]},
            {"metric": "final_adaptive_target_fraction", "value": aef[f"{args.adaptive_label}_target_fraction"].iloc[-1]},
            {"metric": "final_control_total_bases", "value": aef["control_total_bases"].iloc[-1]},
            {"metric": "final_control_target_bases", "value": aef["control_target_bases"].iloc[-1]},
            {"metric": "final_control_target_fraction", "value": aef["control_target_fraction"].iloc[-1]},
        ]
    )
    summary.to_csv(target_table_dir / f"analysis_summary_{species_slug}.csv", index=False)
    plot_barcode_diagnostics(barcode_data, chunk_data, barcode, barcode_plot_dir)
    if write_barcode_decision_outputs:
        plot_barcode_decision_views(
            decision_data, classifier_metrics, barcode, barcode_plot_dir
        )
    plot_target_outputs(aef, coverage, barcode, target_species, args.adaptive_label, target_plot_dir, args.plot_pseudocount_aef)


def write_manifest(
    args: argparse.Namespace,
    paths: dict[str, Path | None],
    groups: list[tuple[str, list[str]]],
    channel_conditions: dict[int, str],
    cache: Path,
) -> None:
    output_dir = Path(paths["output_dir"])
    manifest = {
        "created_at_unix": time.time(),
        "formula": "(adaptive_target_bases/adaptive_total_bases)/(control_target_bases/control_total_bases)",
        "decision_reporting": {
            "classifier": "barcode-level viral/non-viral prediction from the last genuine online minimap call",
            "policy": "stop_receiving=accepted; unblock=rejection_requested; proceed=continue_unresolved; missing=no_recorded_action",
            "observed": "signal_positive=completed; data_service_unblock_mux_change=unblock_observed; all others=other_end_reason",
            "truth": "viral when mapped to the combined viral reference with post-hoc MAPQ >= mapq_min; otherwise non-viral",
            "notebook_compatibility": "observed-outcome confusion follows data_analysis_playback.ipynb end_reason rule using barcode-level viral/non-viral truth",
        },
        "groups": [{"target_species": species, "barcodes": barcodes} for species, barcodes in groups],
        "paths": {key: str(value) if value is not None else None for key, value in paths.items()},
        "truth_cache": str(cache),
        "mapq_min": args.mapq_min,
        "time_bin_seconds": args.time_bin_seconds,
        "control_target_pseudocount": args.control_target_pseudocount,
        "plot_pseudocount_aef": args.plot_pseudocount_aef,
        "adaptive_condition": args.adaptive_condition,
        "adaptive_label": args.adaptive_label,
        "channel_counts_basis": (
            "generated channels.toml when available, with observed readfish TSV "
            "conditions checked for agreement; otherwise unique TSV channels"
        ),
        "channel_counts": {str(condition): int(count) for condition, count in pd.Series(channel_conditions).value_counts().items()},
    }
    (output_dir / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    args = build_parser().parse_args()
    validate_analysis_args(args)
    groups = parse_analysis_groups(args)
    paths = resolve_inputs(args)
    output_dir = Path(paths["output_dir"])
    plot_root = output_dir / "plots"
    table_root = output_dir / "tables"
    plot_root.mkdir(parents=True, exist_ok=True)
    table_root.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    seq_summary = pd.read_csv(paths["sequencing_summary"], sep="\t", low_memory=False)
    readfish = pd.read_csv(paths["readfish_tsv"], sep="\t", low_memory=False)
    readfish_per_read = collapse_readfish_per_read(readfish, args.adaptive_condition, args.adaptive_label)
    if paths["mapped_chunks_paf"] is not None:
        online_hits = read_online_paf_hits(Path(paths["mapped_chunks_paf"]))
        readfish_per_read = readfish_per_read.merge(online_hits, on="read_id", how="left")
    else:
        readfish_per_read["classifier_hit_contigs"] = np.nan
    readfish_per_read.to_csv(table_root / "minimap_only_readfish_per_read.csv", index=False)
    channel_conditions = fixed_channel_conditions(
        readfish,
        args.adaptive_condition,
        args.adaptive_label,
        Path(paths["channels_toml"]) if paths["channels_toml"] is not None else None,
    )
    full_merged, cache = load_or_build_merged(args, paths, seq_summary, readfish_per_read, channel_conditions)
    reference_lengths, species_by_contig = parse_fasta_lengths(Path(paths["truth_reference"]))

    barcodes_with_decision_outputs: set[str] = set()
    for target_species, barcodes in groups:
        for barcode in barcodes:
            print(f"Analysing {barcode} target={target_species}")
            analyse_barcode(
                args=args,
                full_merged=full_merged,
                readfish=readfish,
                target_species=target_species,
                barcode=barcode,
                reference_lengths=reference_lengths,
                species_by_contig=species_by_contig,
                plot_root=plot_root,
                table_root=table_root,
                write_barcode_decision_outputs=barcode not in barcodes_with_decision_outputs,
            )
            barcodes_with_decision_outputs.add(barcode)

    batch_timing = parse_batch_timing(paths["readfish_log"])
    if not batch_timing.empty:
        batch_timing.to_csv(table_root / "readfish_batch_timing.csv", index=False)
        plot_run_timing(batch_timing, plot_root)
    write_manifest(args, paths, groups, channel_conditions, cache)
    print(f"Saved outputs to {output_dir}")


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
