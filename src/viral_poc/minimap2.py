from __future__ import annotations

import csv
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

try:
    import resource
except ImportError:  # pragma: no cover - Windows has no resource module.
    resource = None

from .metrics import apply_threshold, compute_metrics
from .utils import ensure_dir, format_missing_tool, read_tsv, write_tsv

PREDICTION_COLUMNS = [
    "read_id",
    "dataset",
    "genome_id",
    "accession",
    "taxid",
    "species",
    "genus",
    "family",
    "label",
    "prefix_length",
    "target_name",
    "mapq",
    "aligned_fraction",
    "identity",
    "identity_source",
    "score",
    "threshold_mapq",
    "threshold_min_aligned_fraction",
    "threshold_min_identity",
    "prediction",
]

THRESHOLD_COLUMNS = [
    "mapq",
    "min_aligned_fraction",
    "min_identity",
    "prefix_length",
    "n",
    "positives",
    "negatives",
    "auroc",
    "auprc",
    "sensitivity",
    "specificity",
    "precision",
    "f1",
    "false_positive_rate",
    "false_negative_rate",
    "mcc",
    "balanced_accuracy",
    "viral_recall",
    "background_rejection",
    "enrichment_factor",
    "false_rejection_rate_for_viral_reads",
    "tp",
    "tn",
    "fp",
    "fn",
]


def require_minimap2(tool: str) -> None:
    if shutil.which(tool) is None:
        raise RuntimeError(format_missing_tool(tool))


def build_index(
    tool: str,
    train_fasta: Path,
    index_path: Path,
    preset: str | None = None,
    k: int | None = None,
    w: int | None = None,
) -> float:
    ensure_dir(index_path.parent)
    cmd = [tool]
    if preset:
        cmd.extend(["-x", preset])
    if k is not None:
        cmd.extend(["-k", str(k)])
    if w is not None:
        cmd.extend(["-w", str(w)])
    cmd.extend(["-d", str(index_path), str(train_fasta)])
    start = time.perf_counter()
    subprocess.run(cmd, check=True)
    return time.perf_counter() - start


def run_mapping(
    tool: str,
    preset: str,
    threads: int,
    index_path: Path,
    query_fasta: Path,
    paf_path: Path,
    *,
    quiet_stderr: bool = False,
) -> float:
    ensure_dir(paf_path.parent)
    start = time.perf_counter()
    with open(paf_path, "w", encoding="utf-8") as out_handle:
        cmd = [tool, "-x", preset, "-t", str(threads), str(index_path), str(query_fasta)]
        if quiet_stderr:
            completed = subprocess.run(cmd, check=False, stdout=out_handle, stderr=subprocess.PIPE, text=True)
            if completed.returncode != 0:
                stderr_tail = (completed.stderr or "").strip()[-4000:]
                raise RuntimeError(f"minimap2 mapping failed with exit code {completed.returncode}: {stderr_tail}")
        else:
            subprocess.run(cmd, check=True, stdout=out_handle)
    return time.perf_counter() - start


def parse_paf_best(path: Path) -> dict[str, dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return best
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 12:
                continue
            query = parts[0]
            query_len = int(parts[1])
            target = parts[5]
            matches = int(parts[9])
            block_len = int(parts[10])
            mapq = int(parts[11])
            if block_len <= 0 or query_len <= 0:
                continue
            identity, identity_source = _alignment_identity(parts[12:], matches, block_len)
            aligned_fraction = block_len / query_len
            score = identity * aligned_fraction
            row = {
                "target_name": target,
                "mapq": mapq,
                "aligned_fraction": aligned_fraction,
                "identity": identity,
                "identity_source": identity_source,
                "score": score,
            }
            if query not in best or score > float(best[query]["score"]):
                best[query] = row
    return best


def merge_predictions(prefix_tsv: Path, paf_path: Path) -> list[dict[str, Any]]:
    alignments = parse_paf_best(paf_path)
    rows: list[dict[str, Any]] = []
    for row in read_tsv(prefix_tsv):
        aln = alignments.get(row["read_id"], {})
        rows.append(
            {
                **row,
                "target_name": aln.get("target_name", ""),
                "mapq": aln.get("mapq", 0),
                "aligned_fraction": float(aln.get("aligned_fraction", 0.0)),
                "identity": float(aln.get("identity", 0.0)),
                "identity_source": aln.get("identity_source", "none"),
                "score": float(aln.get("score", 0.0)),
            }
        )
    return rows


def _alignment_identity(tags: list[str], matches: int, block_len: int) -> tuple[float, str]:
    tag_values = _parse_paf_tags(tags)
    for tag_name in ("dv", "de"):
        if tag_name in tag_values:
            divergence = tag_values[tag_name]
            return max(0.0, min(1.0, 1.0 - divergence)), tag_name
    return matches / block_len, "nmatch_over_block"


def _parse_paf_tags(tags: list[str]) -> dict[str, float]:
    values: dict[str, float] = {}
    for tag in tags:
        parts = tag.split(":", 2)
        if len(parts) != 3:
            continue
        name, tag_type, value = parts
        if tag_type != "f":
            continue
        try:
            values[name] = float(value)
        except ValueError:
            continue
    return values


def threshold_grid(config: dict[str, Any]) -> list[dict[str, float]]:
    grid = config["minimap2"]["threshold_grid"]
    thresholds: list[dict[str, float]] = []
    for mapq in grid["mapq"]:
        for aligned in grid["min_aligned_fraction"]:
            for identity in grid["min_identity"]:
                thresholds.append(
                    {
                        "mapq": int(mapq),
                        "min_aligned_fraction": float(aligned),
                        "min_identity": float(identity),
                    }
                )
    return thresholds


def sweep_thresholds(rows: list[dict[str, Any]], thresholds: list[dict[str, float]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for threshold in thresholds:
        for metric_row in compute_metrics(rows, threshold):
            out.append({**threshold, **metric_row})
    return out


def select_threshold(sweep_rows: list[dict[str, Any]], metric: str = "f1") -> dict[str, float]:
    if not sweep_rows:
        raise RuntimeError("No threshold rows are available for selection.")
    aggregate: dict[tuple[int, float, float], list[float]] = {}
    for row in sweep_rows:
        key = (int(row["mapq"]), float(row["min_aligned_fraction"]), float(row["min_identity"]))
        aggregate.setdefault(key, []).append(float(row.get(metric, 0.0)))
    best_key = max(aggregate, key=lambda key: (sum(aggregate[key]) / len(aggregate[key]), key[0], key[1], key[2]))
    return {
        "mapq": best_key[0],
        "min_aligned_fraction": best_key[1],
        "min_identity": best_key[2],
    }


def finalize_predictions(rows: list[dict[str, Any]], threshold: dict[str, float]) -> list[dict[str, Any]]:
    finalized: list[dict[str, Any]] = []
    for row in rows:
        finalized.append(
            {
                **row,
                "threshold_mapq": threshold["mapq"],
                "threshold_min_aligned_fraction": threshold["min_aligned_fraction"],
                "threshold_min_identity": threshold["min_identity"],
                "prediction": apply_threshold(row, threshold),
            }
        )
    return finalized


def write_predictions(path: Path, rows: list[dict[str, Any]]) -> None:
    write_tsv(path, rows, PREDICTION_COLUMNS)


def write_metrics(path: Path, rows: list[dict[str, Any]], threshold: dict[str, float]) -> None:
    metrics = compute_metrics(rows, threshold)
    write_tsv(path, metrics, [col for col in THRESHOLD_COLUMNS if col not in {"mapq", "min_aligned_fraction", "min_identity"}])


def write_threshold_sweep(path: Path, rows: list[dict[str, Any]]) -> None:
    write_tsv(path, rows, THRESHOLD_COLUMNS)


def write_speed(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "tool_or_model",
        "variant",
        "dataset",
        "prefix_length",
        "num_reads",
        "num_bases",
        "threads",
        "index_build_seconds",
        "mapping_seconds",
        "total_seconds",
        "reads_per_second",
        "bases_per_second",
        "peak_ram_gb",
    ]
    write_tsv(path, rows, fields)


def speed_rows(
    dataset: str,
    rows: list[dict[str, Any]],
    seconds: float,
    threads: int,
    index_seconds: float = 0.0,
    variant: str = "train_index",
) -> list[dict[str, Any]]:
    by_prefix: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_prefix.setdefault(int(row["prefix_length"]), []).append(row)
    peak_ram_gb = _peak_child_ram_gb()
    out: list[dict[str, Any]] = []
    for prefix, part in sorted(by_prefix.items()):
        num_reads = len(part)
        num_bases = sum(int(row["prefix_length"]) for row in part)
        out.append(
            {
                "tool_or_model": "minimap2",
                "variant": variant,
                "dataset": dataset,
                "prefix_length": prefix,
                "num_reads": num_reads,
                "num_bases": num_bases,
                "threads": threads,
                "index_build_seconds": f"{index_seconds:.6f}",
                "mapping_seconds": f"{seconds:.6f}",
                "total_seconds": f"{(seconds + index_seconds):.6f}",
                "reads_per_second": f"{(num_reads / seconds) if seconds else 0.0:.6f}",
                "bases_per_second": f"{(num_bases / seconds) if seconds else 0.0:.6f}",
                "peak_ram_gb": f"{peak_ram_gb:.6f}",
            }
        )
    return out


def _peak_child_ram_gb() -> float:
    if resource is None:
        return 0.0
    return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / (1024 * 1024)
