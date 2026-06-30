from __future__ import annotations

import csv
import inspect
import itertools
import math
import os
import random
import shlex
import shutil
import subprocess
import sys
import time
import warnings
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable

from .fasta import add_errors, fetch_fasta_subsequence, iter_fasta, load_or_build_fasta_index, normalize_accession, reverse_complement
from .ml_features import tensorize_batch
from .ml_lightning import collate_ml_batch
from .ml_models import DnaTinyCnn, ProteinCnnEncoder, _projection_block, build_model, require_lightning, require_torch
from .utils import ensure_dir, load_config, read_tsv, write_tsv


ROOT = Path(__file__).resolve().parents[2]
POSITIVE_CLASS = "target_viral"
NEGATIVE_CLASSES = {"bacteria", "human", "fungi", "phage", "plant_virus", "plant_organelle", "other_virus"}
COMPARISON_BACKGROUND_REJECTIONS = (0.95, 0.90)

MANIFEST_FIELDS = [
    "accession",
    "source_class",
    "label",
    "is_background",
    "ml_split",
    "species",
    "genus",
    "family",
    "species_id",
    "genus_id",
    "family_id",
    "negative_group",
    "fasta_path",
    "sequence_id",
]

VAL_PREFIX_FIELDS = [
    "read_id",
    "dataset",
    "source_accession",
    "source_class",
    "negative_group",
    "species",
    "genus",
    "family",
    "label",
    "is_background",
    "species_id",
    "genus_id",
    "family_id",
    "prefix_length",
    "ani_to_nearest_index",
    "ani_bin",
    "sequence",
]

PREDICTION_FIELDS = [
    "method",
    "read_id",
    "dataset",
    "source_accession",
    "source_class",
    "negative_group",
    "species",
    "genus",
    "family",
    "prefix_length",
    "ani_to_nearest_index",
    "ani_bin",
    "label",
    "logit",
    "probability",
    "threshold",
    "decision",
]

HYBRID_PREDICTION_FIELDS = [
    "method",
    "index_variant",
    "cnn_model",
    "read_id",
    "dataset",
    "source_accession",
    "source_class",
    "negative_group",
    "species",
    "genus",
    "family",
    "prefix_length",
    "ani_to_nearest_index",
    "ani_bin",
    "label",
    "minimap2_mapped",
    "minimap2_mapq",
    "minimap2_decision",
    "cnn_probability",
    "cnn_threshold",
    "cnn_decision",
    "decision",
    "rescued_by_cnn",
    "cnn_rescued_true_positive",
    "cnn_rescued_false_positive",
]

THRESHOLD_FIELDS = [
    "prefix_length",
    "threshold",
    "viral_recall",
    "background_rejection",
    "score",
    "selection_rule",
    "n_viral",
    "n_background",
]

METRIC_FIELDS = [
    "dataset",
    "prefix_length",
    "n",
    "viral_input",
    "viral_kept",
    "background_input",
    "background_rejected",
    "viral_recall",
    "false_viral_rejection_rate",
    "background_rejection",
    "viral_fraction_before",
    "viral_fraction_after",
    "enrichment_factor",
    "total_kept_fraction",
]

DIAGNOSTIC_VIRAL_FIELDS = [
    "dataset",
    "prefix_length",
    "source_accession",
    "species",
    "family",
    "ani_bin",
    "n",
    "viral_kept",
    "viral_recall",
    "probability_mean",
    "probability_median",
    "probability_min",
    "probability_max",
]

DIAGNOSTIC_BACKGROUND_FIELDS = [
    "dataset",
    "prefix_length",
    "negative_group",
    "n",
    "background_rejected",
    "false_positive",
    "background_rejection",
    "false_positive_rate",
    "probability_mean",
    "probability_median",
    "probability_min",
    "probability_max",
]

DIAGNOSTIC_TOP_FIELDS = ["rank", *PREDICTION_FIELDS]

SPEED_FIELDS = [
    "model",
    "dataset",
    "num_reads",
    "num_bases",
    "batch_size",
    "device",
    "feature_extraction_seconds",
    "model_forward_seconds",
    "total_seconds",
    "reads_per_second",
    "bases_per_second",
    "estimated_ms_per_read",
    "gpu_memory_gb",
]

SUMMARY_FIELDS = [
    "method",
    "prefix_length",
    "viral_recall",
    "false_viral_rejection_rate",
    "background_rejection",
    "viral_fraction_before",
    "viral_fraction_after",
    "enrichment_factor",
    "total_kept_fraction",
    "reads_per_second",
    "estimated_ms_per_read",
]

HYBRID_RESCUE_FIELDS = [
    "method",
    "index_variant",
    "cnn_model",
    "dataset",
    "prefix_length",
    "n",
    "minimap2_positive",
    "minimap2_negative",
    "cnn_rescued_true_positive",
    "cnn_rescued_false_positive",
    "hybrid_total_positive",
    "cnn_rescue_fraction",
]

HYBRID_SPEED_FIELDS = [
    "method",
    "index_variant",
    "cnn_model",
    "dataset",
    "num_reads",
    "num_bases",
    "minimap2_mapping_seconds",
    "cnn_total_seconds",
    "minimap2_negative_fraction",
    "hybrid_total_seconds",
    "reads_per_second",
    "estimated_ms_per_read",
]

ANI_COMPARISON_DATASETS = ["viral_test", "negative_all", "wastewater_mixture"]
ANI_PREFIX_HISTORY_LENGTHS = [200, 400, 600, 800, 1000, 1200, 1600]

ANI_VAL_HISTORY_FIELDS = [
    "epoch",
    "val_loss_total",
    "val_binary_loss",
    "val_taxonomy_loss",
    "val_oe_entropy_loss",
    "val_rank_score",
    "val_adaptive_score",
    "val_weighted_adaptive_score",
    "val_viral_recall_mean",
    "val_background_rejection_mean",
    "val_weighted_viral_recall",
    "val_weighted_background_rejection",
    "val_recall_at_br99_mean_equal",
    "val_recall_at_br99_min",
    "val_recall_at_br99_long_mean",
    "val_br99_overall_score",
    "val_br99_recall_mean",
    "val_br99_min_prefix_recall",
    "val_br99_minimap2_margin_mean",
    "val_br99_paper_score",
    "val_threshold_mean",
    *[f"val_viral_recall_{prefix}" for prefix in ANI_PREFIX_HISTORY_LENGTHS],
    *[f"val_background_rejection_{prefix}" for prefix in ANI_PREFIX_HISTORY_LENGTHS],
    *[f"val_threshold_{prefix}" for prefix in ANI_PREFIX_HISTORY_LENGTHS],
    *[f"val_br99_recall_{prefix}" for prefix in ANI_PREFIX_HISTORY_LENGTHS],
    *[f"val_br99_background_rejection_{prefix}" for prefix in ANI_PREFIX_HISTORY_LENGTHS],
    *[f"val_br99_minimap2_margin_{prefix}" for prefix in ANI_PREFIX_HISTORY_LENGTHS],
    "val_auroc",
    "val_auprc",
    "val_precision",
    "val_f1",
    "val_balanced_accuracy",
    "val_species_accuracy",
    "val_genus_accuracy",
    "val_family_accuracy",
    "val_species_n",
    "val_genus_n",
    "val_family_n",
    "val_phage_rejection",
    "val_bg_taxonomy_entropy_mean",
    "val_bg_taxonomy_high_conf_rate",
    "val_in_taxonomy_entropy_mean",
    "test_family_out_viral_recall_mean",
    *[f"test_family_out_viral_recall_{prefix}" for prefix in ANI_PREFIX_HISTORY_LENGTHS],
    *[f"test_family_out_n_{prefix}" for prefix in ANI_PREFIX_HISTORY_LENGTHS],
    *[f"test_family_out_probability_mean_{prefix}" for prefix in ANI_PREFIX_HISTORY_LENGTHS],
]


def prepare_ani_cnn_data(config: dict[str, Any]) -> dict[str, str]:
    data_cfg = config["data"]
    manifest_dir = ensure_dir(data_cfg["manifest_dir"])
    seed = int(config["project"].get("seed", 42))

    human_viruses = _read_csv(data_cfg["human_viruses_csv"])
    selected = _selected_rows_for_config(config)
    selected_by_role = _selected_accessions_by_role(selected)
    selected_by_role["test"].update(_taxonomic_holdout_accessions(config, human_viruses))
    taxonomy = _build_taxonomy_context(config, human_viruses=human_viruses, selected=selected)
    positive_train = [
        _manifest_row(row, label=1, ml_split="train", negative_group="", taxonomy=taxonomy)
        for row in human_viruses
        if row.get("accession") not in selected_by_role["test"] | selected_by_role["validation"]
    ]
    positive_val = [
        _manifest_row(row, label=1, ml_split="val", negative_group="", taxonomy=taxonomy)
        for row in selected
        if row.get("role") == "validation" and row.get("accession") not in selected_by_role["test"]
    ]

    negative_test_accessions = {
        row.get("source_accession", "")
        for row in _read_csv(data_cfg["negative_test_truth"])
        if row.get("source_accession")
    }
    negative_train, negative_val = _negative_manifest_rows(config, negative_test_accessions, taxonomy=taxonomy)
    train_rows = positive_train + negative_train
    val_rows = positive_val + negative_val
    if not positive_train:
        raise RuntimeError("No ANI CNN positive train rows were produced.")
    if not negative_train:
        raise RuntimeError("No ANI CNN negative train rows were produced.")
    if not val_rows:
        raise RuntimeError("No ANI CNN validation rows were produced.")

    train_path = manifest_dir / "train_genomes.tsv"
    val_path = manifest_dir / "val_genomes.tsv"
    manifest_path = manifest_dir / "ani_cnn_manifest.tsv"
    val_prefix_path = manifest_dir / "val_prefixes.tsv"
    summary_path = manifest_dir / "manifest_summary.tsv"

    write_tsv(train_path, train_rows, MANIFEST_FIELDS)
    write_tsv(val_path, val_rows, MANIFEST_FIELDS)
    write_tsv(manifest_path, train_rows + val_rows, MANIFEST_FIELDS)
    val_prefixes = _validation_prefix_rows(config, negative_val, seed, taxonomy)
    write_tsv(val_prefix_path, val_prefixes, VAL_PREFIX_FIELDS)
    write_tsv(summary_path, _manifest_summary_rows(train_rows, val_rows, val_prefixes), ["section", "group", "n"])
    print(f"ANI CNN train positives={len(positive_train)} train negatives={len(negative_train)}", flush=True)
    print(f"ANI CNN validation prefixes={len(val_prefixes)}", flush=True)
    return {
        "manifest": str(manifest_path),
        "train_genomes": str(train_path),
        "val_genomes": str(val_path),
        "val_prefixes": str(val_prefix_path),
        "summary": str(summary_path),
    }


def _selected_accessions_by_role(rows: list[dict[str, str]]) -> dict[str, set[str]]:
    out = {"test": set(), "validation": set()}
    for row in rows:
        role = row.get("role", "")
        if role in out and row.get("accession"):
            out[role].add(row["accession"])
    return out


def _selected_rows_for_config(config: dict[str, Any]) -> list[dict[str, str]]:
    data_cfg = config["data"]
    if not bool(data_cfg.get("exclude_selected_ani_splits", True)):
        return []
    return _read_csv(data_cfg["selected_genomes_csv"])


def _taxonomic_holdout_accessions(config: dict[str, Any], human_viruses: list[dict[str, str]]) -> set[str]:
    holdout = config.get("data", {}).get("taxonomic_holdout") or {}
    rank = str(holdout.get("rank", "")).strip().lower()
    value = _clean_taxon(str(holdout.get("test_value", ""))).lower()
    if rank not in {"species", "genus", "family"} or not value:
        return set()
    return {
        row["accession"]
        for row in human_viruses
        if row.get("accession") and _clean_taxon(row.get(rank, "")).lower() == value
    }


def _build_taxonomy_context(
    config: dict[str, Any],
    human_viruses: list[dict[str, str]] | None = None,
    selected: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    data_cfg = config["data"]
    runtime_counts = data_cfg.get("runtime_taxonomy_counts") or config.get("runtime_taxonomy_counts")
    if runtime_counts and human_viruses is None and selected is None:
        maps = {
            rank: {
                f"{rank}_{index}": index
                for index in range(int(runtime_counts.get(f"num_{rank}", 0) or 0))
            }
            for rank in ["species", "genus", "family"]
        }
        return {
            "rows_by_accession": {},
            "maps": maps,
            "num_species": len(maps["species"]),
            "num_genus": len(maps["genus"]),
            "num_family": len(maps["family"]),
        }

    human_viruses = human_viruses if human_viruses is not None else _read_csv(data_cfg["human_viruses_csv"])
    selected = selected if selected is not None else _selected_rows_for_config(config)
    selected_by_role = _selected_accessions_by_role(selected)
    excluded = selected_by_role["test"] | selected_by_role["validation"] | _taxonomic_holdout_accessions(config, human_viruses)
    train_rows = [row for row in human_viruses if row.get("accession") and row.get("accession") not in excluded]
    maps = {
        rank: {
            value: index
            for index, value in enumerate(
                sorted({_clean_taxon(row.get(rank, "")) for row in train_rows if _clean_taxon(row.get(rank, ""))})
            )
        }
        for rank in ["species", "genus", "family"]
    }
    return {
        "rows_by_accession": {row.get("accession", ""): row for row in human_viruses if row.get("accession")},
        "maps": maps,
        "num_species": len(maps["species"]),
        "num_genus": len(maps["genus"]),
        "num_family": len(maps["family"]),
    }


def _clean_taxon(value: str | None) -> str:
    text = str(value or "").strip()
    if not text or text.lower() in {"unknown", "nan", "none", "na", "n/a"}:
        return ""
    return text


def _taxonomy_ids_for_accession(accession: str, taxonomy: dict[str, Any]) -> dict[str, int]:
    row = taxonomy.get("rows_by_accession", {}).get(accession, {})
    out: dict[str, int] = {}
    for rank in ["species", "genus", "family"]:
        value = _clean_taxon(row.get(rank, ""))
        out[f"{rank}_id"] = int(taxonomy.get("maps", {}).get(rank, {}).get(value, -1))
    return out


def _negative_manifest_rows(
    config: dict[str, Any],
    negative_test_accessions: set[str],
    taxonomy: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data_cfg = config["data"]
    rows = read_tsv(data_cfg["split_assignments"])
    seed = int(config["project"].get("seed", 42))
    val_fraction = float(data_cfg.get("negative_val_fraction", 0.1))
    reuse_human = bool(data_cfg.get("reuse_human_negative_for_train_val", False))
    by_class: dict[str, list[dict[str, str]]] = {}
    explicit_split_rows = False
    for row in rows:
        source_class = row.get("source_class", "")
        if source_class not in NEGATIVE_CLASSES:
            continue
        if not row.get("fasta_path") or not row.get("sequence_id") or not row.get("accession"):
            continue
        if row.get("ml_split") in {"train", "val", "test"}:
            explicit_split_rows = True
        if row["accession"] in negative_test_accessions and source_class != "human":
            continue
        by_class.setdefault(source_class, []).append(row)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for source_class, class_rows in sorted(by_class.items()):
        unique = _unique_by_accession(class_rows)
        if explicit_split_rows:
            if source_class == "human" and reuse_human:
                for row in unique:
                    train_rows.append(_manifest_row(row, label=0, ml_split="train", negative_group=source_class, taxonomy=taxonomy))
                    val_rows.append(_manifest_row(row, label=0, ml_split="val", negative_group=source_class, taxonomy=taxonomy))
                continue
            for row in unique:
                ml_split = row.get("ml_split", "train")
                if ml_split == "test":
                    continue
                target_split = "val" if ml_split == "val" else "train"
                target = val_rows if target_split == "val" else train_rows
                target.append(_manifest_row(row, label=0, ml_split=target_split, negative_group=source_class, taxonomy=taxonomy))
            continue
        rng = random.Random(f"{seed}|{source_class}|negative_split")
        rng.shuffle(unique)
        if source_class == "human":
            train_rows.extend(_manifest_row(row, label=0, ml_split="train", negative_group=source_class, taxonomy=taxonomy) for row in unique)
            val_rows.extend(_manifest_row(row, label=0, ml_split="val", negative_group=source_class, taxonomy=taxonomy) for row in unique)
            continue
        n = len(unique)
        n_val = min(max(1 if n > 1 else 0, int(round(n * val_fraction))), max(n - 1, 0))
        val_accessions = {row["accession"] for row in unique[:n_val]}
        for row in unique:
            ml_split = "val" if row["accession"] in val_accessions else "train"
            target = val_rows if ml_split == "val" else train_rows
            target.append(_manifest_row(row, label=0, ml_split=ml_split, negative_group=source_class, taxonomy=taxonomy))
    return train_rows, val_rows


def _manifest_row(
    row: dict[str, str],
    label: int,
    ml_split: str,
    negative_group: str,
    taxonomy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source_class = row.get("source_class", POSITIVE_CLASS if label == 1 else negative_group)
    taxonomy_ids = _taxonomy_ids_for_accession(row.get("accession", ""), taxonomy) if label == 1 and taxonomy else {"species_id": -1, "genus_id": -1, "family_id": -1}
    return {
        "accession": row.get("accession", ""),
        "source_class": source_class,
        "label": label,
        "is_background": int(label == 0),
        "ml_split": ml_split,
        "species": row.get("species", "unknown"),
        "genus": row.get("genus", "unknown"),
        "family": row.get("family", "unknown"),
        "species_id": taxonomy_ids["species_id"],
        "genus_id": taxonomy_ids["genus_id"],
        "family_id": taxonomy_ids["family_id"],
        "negative_group": "" if label == 1 else (negative_group or source_class),
        "fasta_path": row.get("fasta_path", ""),
        "sequence_id": row.get("sequence_id", ""),
    }


def _validation_prefix_rows(
    config: dict[str, Any],
    negative_val_rows: list[dict[str, Any]],
    seed: int,
    taxonomy: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    data_cfg = config["data"]
    rng = random.Random(seed)
    print("Preparing ANI CNN validation prefixes from fixed viral validation reads", flush=True)
    holdout_accessions = (
        _taxonomic_holdout_accessions(config, _read_csv(data_cfg["human_viruses_csv"]))
        if data_cfg.get("human_viruses_csv") and bool(data_cfg.get("exclude_taxonomic_holdout_from_validation", True))
        else set()
    )
    positives = [
        _with_taxonomy_labels(_truth_to_prefix_row(row, label=1), taxonomy)
        for row in _read_csv(data_cfg["viral_validation_truth"])
        if row.get("source_accession", "") not in holdout_accessions
    ]
    max_pos = data_cfg.get("val_max_positive_prefixes")
    if max_pos and len(positives) > int(max_pos):
        positives = rng.sample(positives, int(max_pos))

    fixed_negative_path = data_cfg.get("negative_validation_truth")
    if fixed_negative_path:
        path = Path(fixed_negative_path)
        if not path.exists():
            raise RuntimeError(f"Configured negative_validation_truth does not exist: {path}")
        return positives + _fixed_validation_negative_prefix_rows(
            path,
            rng=rng,
            per_group=int(data_cfg.get("val_negative_prefixes_per_group", 1500)),
            taxonomy=taxonomy,
        )

    negative_prefixes: list[dict[str, Any]] = []
    sampler = AniGenomeSampler(config, negative_val_rows, seed=seed + 404, use_training_prefix_weights=False)
    per_group = int(data_cfg.get("val_negative_prefixes_per_group", 1500))
    rows_by_group: dict[str, list[dict[str, Any]]] = {}
    for row in negative_val_rows:
        rows_by_group.setdefault(row["negative_group"], []).append(row)
    for group, rows in sorted(rows_by_group.items()):
        if not rows:
            continue
        print(f"  sampling validation negatives for {group}: {per_group} prefixes from {len(rows)} genomes", flush=True)
        for index in range(per_group):
            item = sampler.sample(label=0, rows=rows)
            negative_prefixes.append(
                {
                    "read_id": f"val_negative|{group}|{index}",
                    "dataset": f"negative_{group}",
                    "source_accession": item["accession"],
                    "source_class": item["source_class"],
                    "negative_group": group,
                    "species": item.get("species", "unknown"),
                    "genus": item.get("genus", "unknown"),
                    "family": item.get("family", "unknown"),
                    "label": 0,
                    "is_background": 1,
                    "species_id": -1,
                    "genus_id": -1,
                    "family_id": -1,
                    "prefix_length": item["prefix_length"],
                    "ani_to_nearest_index": "",
                    "ani_bin": "",
                    "sequence": item["sequence"],
                }
            )
    return positives + negative_prefixes


def _fixed_validation_negative_prefix_rows(
    path: Path,
    rng: random.Random,
    per_group: int,
    taxonomy: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rows = [_with_taxonomy_labels(_truth_to_prefix_row(row, label=0), taxonomy) for row in _read_csv(path)]
    if not rows:
        raise RuntimeError(f"No validation negative prefixes found in {path}")

    rows_by_group: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        group = str(row.get("negative_group") or row.get("source_class") or "background")
        row["negative_group"] = group
        rows_by_group.setdefault(group, []).append(row)

    out: list[dict[str, Any]] = []
    for group, group_rows in sorted(rows_by_group.items()):
        selected = group_rows
        if per_group > 0 and len(group_rows) > per_group:
            selected = rng.sample(group_rows, per_group)
        print(
            f"  using fixed validation negatives for {group}: {len(selected)} prefixes from {path}",
            flush=True,
        )
        out.extend(selected)
    return out


def _truth_to_prefix_row(row: dict[str, str], label: int) -> dict[str, Any]:
    return {
        "read_id": row.get("read_id", ""),
        "dataset": row.get("dataset", ""),
        "source_accession": row.get("source_accession", ""),
        "source_class": row.get("source_class", ""),
        "negative_group": row.get("negative_group", ""),
        "species": row.get("species", "unknown"),
        "genus": row.get("genus", "unknown"),
        "family": row.get("family", "unknown"),
        "label": label,
        "is_background": int(label == 0),
        "species_id": int(row.get("species_id", -1) or -1),
        "genus_id": int(row.get("genus_id", -1) or -1),
        "family_id": int(row.get("family_id", -1) or -1),
        "prefix_length": int(row.get("prefix_length", 0) or 0),
        "ani_to_nearest_index": row.get("ani_to_nearest_index", ""),
        "ani_bin": row.get("ani_bin", ""),
        "sequence": row.get("sequence", ""),
    }


def _with_taxonomy_labels(row: dict[str, Any], taxonomy: dict[str, Any] | None) -> dict[str, Any]:
    if not taxonomy or int(row.get("label", 0)) != 1:
        return {**row, "is_background": int(int(row.get("label", 0)) == 0)}
    labels = _taxonomy_ids_for_accession(str(row.get("source_accession", "")), taxonomy)
    source = taxonomy.get("rows_by_accession", {}).get(str(row.get("source_accession", "")), {})
    return {
        **row,
        "species": row.get("species") or source.get("species", "unknown"),
        "genus": row.get("genus") or source.get("genus", "unknown"),
        "family": row.get("family") or source.get("family", "unknown"),
        "is_background": 0,
        **labels,
    }


def _manifest_summary_rows(train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]], val_prefixes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for section, rows in [("train_genomes", train_rows), ("val_genomes", val_rows), ("val_prefixes", val_prefixes)]:
        counts: dict[str, int] = {}
        for row in rows:
            group = row.get("negative_group") or row.get("source_class") or str(row.get("label", ""))
            counts[group] = counts.get(group, 0) + 1
        out.extend({"section": section, "group": group, "n": count} for group, count in sorted(counts.items()))
    return out


def _distributed_rank() -> int:
    try:
        torch = require_torch()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return int(torch.distributed.get_rank())
    except Exception:
        pass
    for name in ["RANK", "LOCAL_RANK", "SLURM_PROCID"]:
        value = os.environ.get(name)
        if value not in {None, ""}:
            try:
                return int(value)
            except ValueError:
                continue
    return 0


def _ranked_seed(seed: int | str, rank: int) -> int | str:
    return seed if int(rank) == 0 else f"{seed}|rank{rank}"


def _sample_ani_training_error_rates(data_cfg: dict[str, Any], rng: random.Random) -> tuple[float, float, float]:
    profile = data_cfg.get("error_rate_profile")
    if not profile:
        errors = data_cfg.get("error_rates", {})
        return (
            float(errors.get("substitution", 0.0)),
            float(errors.get("insertion", 0.0)),
            float(errors.get("deletion", 0.0)),
        )

    mode = str(profile.get("mode", "")).strip().lower()
    if mode != "uniform_identity":
        raise RuntimeError(f"Unsupported ANI CNN error_rate_profile mode: {profile.get('mode')}")

    identity_min = float(profile.get("identity_min", 0.91))
    identity_max = float(profile.get("identity_max", 0.96))
    if identity_min > identity_max:
        raise RuntimeError("ANI CNN error_rate_profile identity_min must be <= identity_max.")
    if identity_min < 0.0 or identity_max > 1.0:
        raise RuntimeError("ANI CNN error_rate_profile identity values must be fractions between 0 and 1.")

    total_error = max(0.0, 1.0 - rng.uniform(identity_min, identity_max))
    substitution_fraction = max(0.0, float(profile.get("substitution_fraction", 0.57)))
    insertion_fraction = max(0.0, float(profile.get("insertion_fraction", 0.215)))
    deletion_fraction = max(0.0, float(profile.get("deletion_fraction", 0.215)))
    fraction_total = substitution_fraction + insertion_fraction + deletion_fraction
    if fraction_total <= 0.0:
        raise RuntimeError("ANI CNN error_rate_profile error fractions must sum to > 0.")

    return (
        total_error * substitution_fraction / fraction_total,
        total_error * insertion_fraction / fraction_total,
        total_error * deletion_fraction / fraction_total,
    )


class AniGenomeSampler:
    def __init__(
        self,
        config: dict[str, Any],
        rows: list[dict[str, Any]],
        seed: int | None = None,
        use_training_prefix_weights: bool = True,
        rank: int | None = None,
    ):
        self.config = config
        self.data_cfg = config["data"]
        self.rank = _distributed_rank() if rank is None else int(rank)
        base_seed = seed if seed is not None else int(config["training"].get("seed", config["project"].get("seed", 42)))
        self.rng = random.Random(_ranked_seed(base_seed, self.rank))
        self.rows = rows
        self.use_training_prefix_weights = use_training_prefix_weights
        self.by_label: dict[int, list[dict[str, Any]]] = {}
        for row in rows:
            self.by_label.setdefault(int(row["label"]), []).append(row)
        self.fasta_indexes: dict[str, Any] = {}
        self.sequence_cache: dict[tuple[str, str], str] = {}
        self.index_cache_dir = self.data_cfg.get("index_cache_dir")

    def sample(self, label: int | None = None, rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        choices = rows if rows is not None else self.by_label[int(label if label is not None else self.rng.choice(sorted(self.by_label)))]
        if not choices:
            raise RuntimeError("ANI CNN sampler received an empty row set.")
        for _attempt in range(100):
            row = self.rng.choice(choices)
            seq_len = self._sequence_length(row)
            prefix_lengths = [int(x) for x in self.data_cfg["prefix_lengths"]]
            min_len = int(self.data_cfg.get("min_read_length", max(prefix_lengths)))
            max_len = min(int(self.data_cfg.get("max_read_length", seq_len)), seq_len)
            if max_len < min_len:
                continue
            read_len = self.rng.randint(min_len, max_len)
            start = self.rng.randint(0, seq_len - read_len)
            read = self._subsequence(row, start, start + read_len)
            if self.data_cfg.get("random_reverse_complement", True) and self.rng.random() < 0.5:
                read = reverse_complement(read)
            substitution, insertion, deletion = _sample_ani_training_error_rates(self.data_cfg, self.rng)
            read = add_errors(
                read,
                substitution,
                insertion,
                deletion,
                self.rng,
            )
            available = [prefix for prefix in prefix_lengths if len(read) >= prefix]
            if not available:
                continue
            prefix = self._choose_prefix(available)
            return {
                "sequence": read[:prefix],
                "label": int(row["label"]),
                "prefix_length": prefix,
                "accession": row["accession"],
                "source_class": row["source_class"],
                "negative_group": row.get("negative_group", ""),
                "species": row.get("species", "unknown"),
                "genus": row.get("genus", "unknown"),
                "family": row.get("family", "unknown"),
                "is_background": int(row.get("is_background", int(int(row["label"]) == 0))),
                "species_id": int(row.get("species_id", -1) or -1),
                "genus_id": int(row.get("genus_id", -1) or -1),
                "family_id": int(row.get("family_id", -1) or -1),
            }
        raise RuntimeError("Could not sample a valid ANI CNN read after 100 attempts.")

    def _choose_prefix(self, available: list[int]) -> int:
        weights_cfg = self.data_cfg.get("training_prefix_length_weights", {}) if self.use_training_prefix_weights else {}
        weights: list[float] = []
        if isinstance(weights_cfg, dict):
            for prefix in available:
                value = weights_cfg.get(prefix, weights_cfg.get(str(prefix), 0.0))
                try:
                    weights.append(max(0.0, float(value)))
                except (TypeError, ValueError):
                    weights.append(0.0)
        if weights and sum(weights) > 0:
            return int(self.rng.choices(available, weights=weights, k=1)[0])
        return int(self.rng.choice(available))

    def reseed(self, seed: int | str) -> None:
        self.rng = random.Random(seed)

    def _sequence_length(self, row: dict[str, Any]) -> int:
        try:
            record = self._record_for_row(row)
            return record.length
        except Exception:
            return len(self._sequence(row))

    def _subsequence(self, row: dict[str, Any], start: int, end: int) -> str:
        try:
            record = self._record_for_row(row)
            return fetch_fasta_subsequence(row["fasta_path"], record, start, end)
        except Exception:
            return self._sequence(row)[start:end]

    def _index_for_fasta(self, path: str):
        if path not in self.fasta_indexes:
            self.fasta_indexes[path] = load_or_build_fasta_index(path, self.index_cache_dir)
        return self.fasta_indexes[path]

    def _record_for_row(self, row: dict[str, Any]):
        index = self._index_for_fasta(row["fasta_path"])
        sequence_id = row.get("sequence_id", "")
        if sequence_id in index:
            return index[sequence_id]
        accession = normalize_accession(row.get("accession", ""))
        if accession:
            for record_id, record in index.items():
                if normalize_accession(record_id) == accession:
                    return record
        raise KeyError(sequence_id or row.get("accession", ""))

    def _sequence(self, row: dict[str, Any]) -> str:
        key = (row["fasta_path"], row.get("sequence_id", "") or row.get("accession", ""))
        if key in self.sequence_cache:
            return self.sequence_cache[key]
        accession = normalize_accession(row.get("accession", ""))
        for record in iter_fasta(row["fasta_path"]):
            if record.record_id == row.get("sequence_id", "") or (accession and normalize_accession(record.record_id) == accession):
                self.sequence_cache[key] = record.sequence
                return record.sequence
        raise RuntimeError(f"Could not find sequence {row.get('sequence_id', row.get('accession', ''))} in {row['fasta_path']}")


class AniOnlineDataset:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.rows = read_tsv(Path(config["data"]["manifest_dir"]) / "train_genomes.tsv")
        self.rank = _distributed_rank()
        self.sampler = AniGenomeSampler(config, self.rows, rank=self.rank)
        self.num_reads = int(config["data"]["num_reads_per_epoch"])
        self.labels = sorted(self.sampler.by_label)
        seed = int(config["training"].get("seed", config["project"].get("seed", 42)))
        self.rng = random.Random(_ranked_seed(f"{seed}|ani_online_dataset", self.rank))
        self.viral_fraction = config["data"].get("training_viral_fraction")
        self.background_rows_by_group: dict[str, list[dict[str, Any]]] = {}
        for row in self.rows:
            if int(row["label"]) == 0:
                group = row.get("negative_group") or row.get("source_class") or "background"
                self.background_rows_by_group.setdefault(group, []).append(row)

    def reseed_worker(self, worker_id: int) -> None:
        seed = int(self.config["training"].get("seed", self.config["project"].get("seed", 42)))
        rank_part = f"|rank{self.rank}" if self.rank else ""
        worker_seed = f"{seed}|ani_online_dataset{rank_part}|worker{worker_id}"
        self.rng = random.Random(worker_seed)
        self.sampler.reseed(f"{seed}|ani_genome_sampler{rank_part}|worker{worker_id}")

    def __len__(self) -> int:
        return self.num_reads

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.viral_fraction is not None and 0 in self.sampler.by_label and 1 in self.sampler.by_label:
            if self.rng.random() < float(self.viral_fraction):
                return self.sampler.sample(label=1)
            return self.sampler.sample(label=0, rows=self._background_rows_for_mixture())
        return self.sampler.sample(label=self.labels[index % len(self.labels)])

    def _background_rows_for_mixture(self) -> list[dict[str, Any]]:
        if not self.background_rows_by_group:
            return self.sampler.by_label[0]
        mix = self.config["data"].get("background_training_mix", {})
        available = sorted(self.background_rows_by_group)
        weights = [float(mix.get(group, 0.0)) for group in available]
        if sum(weights) <= 0:
            weights = [1.0] * len(available)
        group = self.rng.choices(available, weights=weights, k=1)[0]
        return self.background_rows_by_group[group]


class AniPrefixDataset:
    def __init__(self, rows: list[dict[str, Any]]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        return {
            **row,
            "label": float(row["label"]),
            "is_background": int(row.get("is_background", int(int(row["label"]) == 0))),
            "species_id": int(row.get("species_id", -1) or -1),
            "genus_id": int(row.get("genus_id", -1) or -1),
            "family_id": int(row.get("family_id", -1) or -1),
            "prefix_length": int(row["prefix_length"]),
            "sequence": row["sequence"],
        }


try:
    import torch as _torch_for_ani_model

    _ANI_MODEL_BASE = _torch_for_ani_model.nn.Module
except ImportError:
    _torch_for_ani_model = None
    _ANI_MODEL_BASE = object


def _freeze_unused_dna_head(model: Any) -> None:
    head = getattr(model, "head", None)
    if head is None:
        return
    for parameter in head.parameters():
        parameter.requires_grad = False


class AniOeCnnModel(_ANI_MODEL_BASE):
    def __init__(self, config: dict[str, Any]):
        torch = require_torch()
        nn = torch.nn
        super().__init__()
        cfg = config["model"]
        taxonomy = _build_taxonomy_context(config)
        self.dna_encoder = DnaTinyCnn({"model": {**cfg, "type": "dna_cnn", "num_classes": 1}})
        _freeze_unused_dna_head(self.dna_encoder)
        hidden = int(cfg.get("hidden_dim", 128))
        dropout = float(cfg.get("dropout", 0.15))
        self.binary_head = nn.Sequential(
            nn.Linear(self.dna_encoder.embedding_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.species_head = nn.Linear(self.dna_encoder.embedding_dim, max(1, int(taxonomy["num_species"])))
        self.genus_head = nn.Linear(self.dna_encoder.embedding_dim, max(1, int(taxonomy["num_genus"])))
        self.family_head = nn.Linear(self.dna_encoder.embedding_dim, max(1, int(taxonomy["num_family"])))

    def forward(self, input_ids, mask=None):
        embedding = self.dna_encoder.encode(input_ids, mask)
        return {
            "binary_logits": self.binary_head(embedding).squeeze(-1),
            "species_logits": self.species_head(embedding),
            "genus_logits": self.genus_head(embedding),
            "family_logits": self.family_head(embedding),
        }


class AniOeCnnKmerModel(_ANI_MODEL_BASE):
    """ANI OE binary model with DNA sequence and cheap read-summary features."""

    def __init__(self, config: dict[str, Any]):
        torch = require_torch()
        nn = torch.nn
        super().__init__()
        cfg = config["model"]
        taxonomy = _build_taxonomy_context(config)
        dropout = float(cfg.get("dropout", 0.15))
        kmer_k = int(cfg.get("kmer_k", 5))
        profile_dim = int(cfg.get("kmer_profile_dim", 4**kmer_k))
        minimizer_dim = int(cfg.get("minimizer_hash_dim", 4096))
        scalar_dim = int(cfg.get("scalar_dim", 4))
        kmer_hidden = int(cfg.get("kmer_hidden_dim", 128))
        minimizer_hidden = int(cfg.get("minimizer_hidden_dim", 128))
        scalar_hidden = int(cfg.get("scalar_hidden_dim", 16))
        fusion_hidden = int(cfg.get("fusion_hidden_dim", 256))
        head_hidden = int(cfg.get("hidden_dim", 128))

        self.dna_encoder = DnaTinyCnn({"model": {**cfg, "type": "dna_cnn", "num_classes": 1}})
        _freeze_unused_dna_head(self.dna_encoder)
        self.kmer_encoder = _projection_block(profile_dim, kmer_hidden, dropout)
        self.minimizer_encoder = _projection_block(minimizer_dim, minimizer_hidden, dropout)
        self.scalar_encoder = _projection_block(scalar_dim, scalar_hidden, dropout)
        self.fusion = _projection_block(
            self.dna_encoder.embedding_dim + kmer_hidden + minimizer_hidden + scalar_hidden,
            fusion_hidden,
            dropout,
        )
        self.binary_head = nn.Sequential(
            nn.Linear(fusion_hidden, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 1),
        )
        self.species_head = nn.Linear(fusion_hidden, max(1, int(taxonomy["num_species"])))
        self.genus_head = nn.Linear(fusion_hidden, max(1, int(taxonomy["num_genus"])))
        self.family_head = nn.Linear(fusion_hidden, max(1, int(taxonomy["num_family"])))

    def forward(self, input_ids, mask, kmer_features, minimizer_features, scalar_features):
        torch = require_torch()
        embedding = torch.cat(
            [
                self.dna_encoder.encode(input_ids, mask),
                self.kmer_encoder(kmer_features),
                self.minimizer_encoder(minimizer_features),
                self.scalar_encoder(scalar_features),
            ],
            dim=-1,
        )
        fused = self.fusion(embedding)
        return {
            "binary_logits": self.binary_head(fused).squeeze(-1),
            "species_logits": self.species_head(fused),
            "genus_logits": self.genus_head(fused),
            "family_logits": self.family_head(fused),
        }


class AniOeCnnLightFeatureModel(_ANI_MODEL_BASE):
    """ANI OE CNN fused with exact k-mer composition and scalar features."""

    def __init__(self, config: dict[str, Any]):
        torch = require_torch()
        nn = torch.nn
        super().__init__()
        cfg = config["model"]
        taxonomy = _build_taxonomy_context(config)
        dropout = float(cfg.get("dropout", 0.15))
        kmer_k = int(cfg.get("kmer_k", 5))
        profile_dim = int(cfg.get("kmer_profile_dim", 4**kmer_k))
        scalar_dim = int(cfg.get("scalar_dim", 4))
        kmer_hidden = int(cfg.get("kmer_hidden_dim", 128))
        scalar_hidden = int(cfg.get("scalar_hidden_dim", 16))
        fusion_hidden = int(cfg.get("fusion_hidden_dim", 256))
        head_hidden = int(cfg.get("hidden_dim", 128))

        self.dna_encoder = DnaTinyCnn({"model": {**cfg, "type": "dna_cnn", "num_classes": 1}})
        _freeze_unused_dna_head(self.dna_encoder)
        self.kmer_encoder = _projection_block(profile_dim, kmer_hidden, dropout)
        self.scalar_encoder = _projection_block(scalar_dim, scalar_hidden, dropout)
        self.fusion = _projection_block(
            self.dna_encoder.embedding_dim + kmer_hidden + scalar_hidden,
            fusion_hidden,
            dropout,
        )
        self.binary_head = nn.Sequential(
            nn.Linear(fusion_hidden, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 1),
        )
        self.species_head = nn.Linear(fusion_hidden, max(1, int(taxonomy["num_species"])))
        self.genus_head = nn.Linear(fusion_hidden, max(1, int(taxonomy["num_genus"])))
        self.family_head = nn.Linear(fusion_hidden, max(1, int(taxonomy["num_family"])))

    def forward(self, input_ids, mask, kmer_features, scalar_features):
        torch = require_torch()
        embedding = torch.cat(
            [
                self.dna_encoder.encode(input_ids, mask),
                self.kmer_encoder(kmer_features),
                self.scalar_encoder(scalar_features),
            ],
            dim=-1,
        )
        fused = self.fusion(embedding)
        return {
            "binary_logits": self.binary_head(fused).squeeze(-1),
            "species_logits": self.species_head(fused),
            "genus_logits": self.genus_head(fused),
            "family_logits": self.family_head(fused),
        }


class AniOeProteinCnnModel(_ANI_MODEL_BASE):
    """ANI OE model over six-frame translated noisy read prefixes."""

    def __init__(self, config: dict[str, Any]):
        torch = require_torch()
        nn = torch.nn
        super().__init__()
        cfg = config["model"]
        taxonomy = _build_taxonomy_context(config)
        dropout = float(cfg.get("dropout", 0.15))
        hidden = int(cfg.get("hidden_dim", 128))

        self.protein_encoder = ProteinCnnEncoder(config)
        self.binary_head = nn.Sequential(
            nn.Linear(self.protein_encoder.embedding_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.species_head = nn.Linear(self.protein_encoder.embedding_dim, max(1, int(taxonomy["num_species"])))
        self.genus_head = nn.Linear(self.protein_encoder.embedding_dim, max(1, int(taxonomy["num_genus"])))
        self.family_head = nn.Linear(self.protein_encoder.embedding_dim, max(1, int(taxonomy["num_family"])))

    def forward(self, aa_ids, aa_mask=None):
        embedding = self.protein_encoder(aa_ids, aa_mask)
        return {
            "binary_logits": self.binary_head(embedding).squeeze(-1),
            "species_logits": self.species_head(embedding),
            "genus_logits": self.genus_head(embedding),
            "family_logits": self.family_head(embedding),
        }


class AniOeDnaProteinCnnModel(_ANI_MODEL_BASE):
    """ANI OE model with fused nucleotide and six-frame protein branches."""

    def __init__(self, config: dict[str, Any]):
        torch = require_torch()
        nn = torch.nn
        super().__init__()
        cfg = config["model"]
        taxonomy = _build_taxonomy_context(config)
        dropout = float(cfg.get("dropout", 0.15))
        fusion_hidden = int(cfg.get("fusion_hidden_dim", 256))
        head_hidden = int(cfg.get("hidden_dim", 128))

        self.dna_encoder = DnaTinyCnn({"model": {**cfg, "type": "dna_cnn", "num_classes": 1}})
        _freeze_unused_dna_head(self.dna_encoder)
        self.protein_encoder = ProteinCnnEncoder(config)
        self.fusion = _projection_block(
            self.dna_encoder.embedding_dim + self.protein_encoder.embedding_dim,
            fusion_hidden,
            dropout,
        )
        self.binary_head = nn.Sequential(
            nn.Linear(fusion_hidden, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 1),
        )
        self.species_head = nn.Linear(fusion_hidden, max(1, int(taxonomy["num_species"])))
        self.genus_head = nn.Linear(fusion_hidden, max(1, int(taxonomy["num_genus"])))
        self.family_head = nn.Linear(fusion_hidden, max(1, int(taxonomy["num_family"])))

    def forward(self, input_ids, mask, aa_ids, aa_mask=None):
        torch = require_torch()
        fused = self.fusion(
            torch.cat(
                [
                    self.dna_encoder.encode(input_ids, mask),
                    self.protein_encoder(aa_ids, aa_mask),
                ],
                dim=-1,
            )
        )
        return {
            "binary_logits": self.binary_head(fused).squeeze(-1),
            "species_logits": self.species_head(fused),
            "genus_logits": self.genus_head(fused),
            "family_logits": self.family_head(fused),
        }


try:
    import pytorch_lightning as _pl

    _LIGHTNING_BASE = _pl.LightningModule
except ImportError:
    _pl = None
    _LIGHTNING_BASE = object


class AniBinaryLightningModule(_LIGHTNING_BASE):
    def __init__(self, config: dict[str, Any]):
        if _pl is None:
            raise RuntimeError("pytorch_lightning is required. Activate the genomic-transformer conda environment.")
        torch = require_torch()
        super().__init__()
        self.save_hyperparameters(config)
        self.config = config
        model_type = str(config["model"].get("type", ""))
        self.is_oe = model_type in {"dna_cnn_ani_oe", "dna_cnn_kmer_ani_oe", "dna_cnn_light_ani_oe", "protein_cnn_ani_oe", "dna_protein_cnn_ani_oe"}
        self.is_kmer_oe = model_type == "dna_cnn_kmer_ani_oe"
        self.is_light_feature_oe = model_type == "dna_cnn_light_ani_oe"
        self.is_protein_oe = model_type == "protein_cnn_ani_oe"
        self.is_dna_protein_oe = model_type == "dna_protein_cnn_ani_oe"
        if self.is_kmer_oe:
            self.model = AniOeCnnKmerModel(config)
        elif self.is_light_feature_oe:
            self.model = AniOeCnnLightFeatureModel(config)
        elif self.is_protein_oe:
            self.model = AniOeProteinCnnModel(config)
        elif self.is_dna_protein_oe:
            self.model = AniOeDnaProteinCnnModel(config)
        elif self.is_oe:
            self.model = AniOeCnnModel(config)
        else:
            self.model = build_model(config)
        self.loss_fn = torch.nn.BCEWithLogitsLoss()
        label_smoothing = float(config["model"].get("label_smoothing", 0.0))
        self.taxonomy_loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.val_rows: list[dict[str, Any]] = []
        self.val_history: list[dict[str, Any]] = []
        self.val_sums: dict[str, float] = {}
        self._family_out_monitor_rows: list[dict[str, Any]] | None = None
        self._warned_family_out_monitor = False

    def forward(self, batch: dict[str, Any]):
        output = self._model_outputs(batch)
        if isinstance(output, dict):
            return output["binary_logits"]
        return output

    def training_step(self, batch: dict[str, Any], batch_idx: int):
        batch_size = int(batch["labels"].shape[0])
        sync_dist = _sync_dist_metrics_enabled(self.config)
        if self.is_oe:
            outputs = self._model_outputs(batch)
            losses = self._oe_losses(outputs, batch)
            self._log_metric("train_loss", losses["loss_total"], prog_bar=True, on_epoch=True, sync_dist=sync_dist, batch_size=batch_size)
            self._log_metric("train_binary_loss", losses["binary_loss"], prog_bar=False, on_epoch=True, sync_dist=sync_dist, batch_size=batch_size)
            self._log_metric("train_taxonomy_loss", losses["taxonomy_loss"], prog_bar=False, on_epoch=True, sync_dist=sync_dist, batch_size=batch_size)
            self._log_metric("train_oe_entropy_loss", losses["oe_entropy_loss"], prog_bar=False, on_epoch=True, sync_dist=sync_dist, batch_size=batch_size)
            return losses["loss_total"]
        logits = self(batch)
        loss = self.loss_fn(logits, batch["labels"])
        self._log_metric("train_loss", loss, prog_bar=True, on_epoch=True, sync_dist=sync_dist, batch_size=batch_size)
        return loss

    def validation_step(self, batch: dict[str, Any], batch_idx: int):
        torch = require_torch()
        batch_size = int(batch["labels"].shape[0])
        if self.is_oe:
            outputs = self._model_outputs(batch)
            logits = outputs["binary_logits"]
            losses = self._oe_losses(outputs, batch)
            loss = losses["loss_total"]
            self._accumulate_validation_diagnostics(outputs, batch, losses)
        else:
            logits = self(batch)
            loss = self.loss_fn(logits, batch["labels"])
            self._add_val_sum("val_loss_total", float(loss.detach().cpu()), len(batch["labels"]))
        probs = torch.sigmoid(logits).detach().cpu().tolist()
        labels = batch["labels"].detach().cpu().tolist()
        negative_groups = batch.get("negative_groups", [""] * len(labels))
        for prob, label, prefix, group in zip(probs, labels, batch["prefix_lengths"], negative_groups):
            self.val_rows.append({"probability": float(prob), "label": int(label), "prefix_length": int(prefix), "negative_group": str(group)})
        self._log_metric("val_loss", loss, prog_bar=True, sync_dist=_sync_dist_metrics_enabled(self.config), batch_size=batch_size)

    def on_validation_epoch_end(self):
        if not self.val_rows:
            return
        sync_dist = _sync_dist_metrics_enabled(self.config)
        thresholds, table = select_adaptive_thresholds(self.val_rows, self.config)
        mean_score = sum(float(row["score"]) for row in table) / len(table)
        mean_recall = sum(float(row["viral_recall"]) for row in table) / len(table)
        mean_rejection = sum(float(row["background_rejection"]) for row in table) / len(table)
        weighted_metrics = _weighted_adaptive_metrics(table, self.config)
        strict_recall_metrics = _strict_recall_at_background_rejection_metrics(table, self.config)
        binary_metrics = _binary_metrics_from_probability_rows(self.val_rows, thresholds)
        rank_score = _rank_score(binary_metrics)
        self._log_metric("val_adaptive_score", mean_score, prog_bar=True, sync_dist=sync_dist)
        self._log_metric("val_weighted_adaptive_score", weighted_metrics["val_weighted_adaptive_score"], prog_bar=True, sync_dist=sync_dist)
        self._log_metric("val_viral_recall_mean", mean_recall, prog_bar=True, sync_dist=sync_dist)
        self._log_metric("val_background_rejection_mean", mean_rejection, prog_bar=True, sync_dist=sync_dist)
        self._log_metric("val_rank_score", rank_score, prog_bar=True, sync_dist=sync_dist)
        history_row = {
            "epoch": int(self.current_epoch),
            "val_rank_score": rank_score,
            "val_adaptive_score": mean_score,
            "val_viral_recall_mean": mean_recall,
            "val_background_rejection_mean": mean_rejection,
            **weighted_metrics,
            **strict_recall_metrics,
            "val_threshold_mean": sum(thresholds.values()) / len(thresholds),
            "val_phage_rejection": _background_rejection_for_group(self.val_rows, thresholds, "phage"),
            **_prefix_validation_history(table),
            **binary_metrics,
            **self._validation_average_rows(),
        }
        history_row.update(self._family_out_monitor_history(thresholds))
        already_logged = {
            "val_rank_score",
            "val_adaptive_score",
            "val_weighted_adaptive_score",
            "val_viral_recall_mean",
            "val_background_rejection_mean",
        }
        dynamic_family_out_fields = sorted(
            name
            for name in history_row
            if name.startswith("test_family_out_viral_") and name not in ANI_VAL_HISTORY_FIELDS
        )
        for name in [*ANI_VAL_HISTORY_FIELDS, *dynamic_family_out_fields]:
            if name in already_logged:
                continue
            if name in history_row and name != "epoch":
                try:
                    is_family_out_monitor = name.startswith("test_family_out_")
                    self._log_metric(
                        name,
                        float(history_row[name]),
                        prog_bar=name in {"val_f1", "val_auprc"},
                        sync_dist=False if is_family_out_monitor else sync_dist,
                        rank_zero_only=True if is_family_out_monitor else None,
                    )
                except (TypeError, ValueError):
                    pass
        self.val_history.append(history_row)
        self.val_rows.clear()
        self.val_sums.clear()

    def _log_metric(self, name: str, value: Any, **kwargs: Any) -> None:
        sync_dist = bool(kwargs.get("sync_dist", False))
        if not sync_dist and _rank_zero_only_metrics_enabled(self.config):
            kwargs["rank_zero_only"] = True
        if kwargs.get("rank_zero_only") is None:
            kwargs.pop("rank_zero_only", None)
        self.log(name, value, **kwargs)

    def _family_out_monitor_history(self, thresholds: dict[int, float]) -> dict[str, Any]:
        training_cfg = self.config.get("training", {})
        if not bool(training_cfg.get("monitor_family_out_during_training", False)):
            return {}
        trainer = getattr(self, "trainer", None)
        if trainer is not None and not bool(getattr(trainer, "is_global_zero", True)):
            return {}
        interval = max(1, int(training_cfg.get("family_out_monitor_interval_epochs", 1)))
        if (int(self.current_epoch) + 1) % interval != 0:
            return {}
        family = _family_out_monitor_family_name(self.config)
        rows = self._load_family_out_monitor_rows()
        if not rows:
            return _family_out_monitor_metrics([], thresholds, family=family)
        torch = require_torch()
        device = next(self.parameters()).device
        batch_size = int(training_cfg.get("family_out_monitor_batch_size", self.config.get("evaluation", {}).get("batch_size", self.config["training"]["batch_size"])))
        probability_rows: list[dict[str, Any]] = []
        was_training = bool(self.training)
        self.eval()
        with torch.no_grad():
            for start in range(0, len(rows), batch_size):
                chunk = rows[start : start + batch_size]
                batch = tensorize_batch(chunk, self.config["model"]["type"], self.config["model"])
                batch["prefix_lengths"] = [int(item["prefix_length"]) for item in chunk]
                batch = {key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()}
                logits = self(batch)
                probs = torch.sigmoid(logits).detach().cpu().tolist()
                for row, prob in zip(chunk, probs):
                    probability_rows.append(
                        {
                            "prefix_length": int(row["prefix_length"]),
                            "label": int(row.get("label", 1)),
                            "probability": float(prob),
                        }
                    )
        if was_training:
            self.train()
        return _family_out_monitor_metrics(probability_rows, thresholds, family=family)

    def _load_family_out_monitor_rows(self) -> list[dict[str, Any]]:
        if self._family_out_monitor_rows is not None:
            return self._family_out_monitor_rows
        path_value = self.config.get("data", {}).get("dataset_truth_paths", {}).get("family_out")
        if not path_value:
            self._warn_family_out_monitor_once("family-out monitoring requested, but data.dataset_truth_paths.family_out is not configured.")
            self._family_out_monitor_rows = []
            return self._family_out_monitor_rows
        path = Path(path_value)
        if not path.exists():
            self._warn_family_out_monitor_once(f"family-out monitoring requested, but truth file is missing: {path}")
            self._family_out_monitor_rows = []
            return self._family_out_monitor_rows
        rows = _dataset_rows(self.config, "family_out")
        if not rows:
            self._warn_family_out_monitor_once(f"family-out monitoring requested, but truth file has zero rows: {path}")
        self._family_out_monitor_rows = rows
        return self._family_out_monitor_rows

    def _warn_family_out_monitor_once(self, message: str) -> None:
        if self._warned_family_out_monitor:
            return
        print(f"WARNING: {message}", flush=True)
        self._warned_family_out_monitor = True

    def configure_optimizers(self):
        torch = require_torch()
        cfg = self.config["training"]
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=float(cfg["learning_rate"]),
            weight_decay=float(cfg.get("weight_decay", 0.0)),
        )
        if str(cfg.get("lr_scheduler", "")).lower() != "warmup_cosine":
            return optimizer
        batches_per_epoch = max(1, math.ceil(int(self.config["data"].get("num_reads_per_epoch", 1)) / int(cfg.get("batch_size", 1))))
        total_steps = max(1, int(cfg.get("epochs", 1)) * batches_per_epoch)
        warmup_steps = max(0, int(cfg.get("warmup_epochs", 0)) * batches_per_epoch)
        min_fraction = float(cfg.get("min_learning_rate_fraction", 0.1))

        def lr_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return max(min_fraction, (step + 1) / warmup_steps)
            progress_den = max(1, total_steps - warmup_steps)
            progress = min(1.0, max(0.0, (step - warmup_steps) / progress_den))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_fraction + (1.0 - min_fraction) * cosine

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    def _model_outputs(self, batch: dict[str, Any]):
        if self.is_kmer_oe:
            return self.model(
                batch["input_ids"],
                batch.get("mask"),
                batch["kmer_features"],
                batch["minimizer_features"],
                batch["scalar_features"],
            )
        if self.is_light_feature_oe:
            return self.model(
                batch["input_ids"],
                batch.get("mask"),
                batch["kmer_features"],
                batch["scalar_features"],
            )
        if self.is_protein_oe:
            return self.model(batch["aa_ids"], batch.get("aa_mask"))
        if self.is_dna_protein_oe:
            return self.model(
                batch["input_ids"],
                batch.get("mask"),
                batch["aa_ids"],
                batch.get("aa_mask"),
            )
        return self.model(batch["input_ids"], batch.get("mask"))

    def write_history(self) -> Path:
        path = Path(self.config["outputs"]["root"]) / "metrics" / f"{self.config['model']['name']}_seed{self.config['training']['seed']}_val_by_epoch.tsv"
        extra_fields = sorted(
            {
                name
                for row in self.val_history
                for name in row
                if name not in ANI_VAL_HISTORY_FIELDS
            }
        )
        write_tsv(path, self.val_history, [*ANI_VAL_HISTORY_FIELDS, *extra_fields])
        return path

    def _oe_losses(self, outputs: dict[str, Any], batch: dict[str, Any]) -> dict[str, Any]:
        torch = require_torch()
        cfg = self.config["model"]
        binary_loss = self.loss_fn(outputs["binary_logits"], batch["labels"])
        species_loss = self._rank_loss(outputs["species_logits"], batch["species_labels"])
        genus_loss = self._rank_loss(outputs["genus_logits"], batch["genus_labels"])
        family_loss = self._rank_loss(outputs["family_logits"], batch["family_labels"])
        taxonomy_ramp = self._taxonomy_weight_ramp()
        taxonomy_loss = (
            taxonomy_ramp * float(cfg.get("species_loss_weight", 0.1)) * species_loss
            + taxonomy_ramp * float(cfg.get("genus_loss_weight", 0.5)) * genus_loss
            + taxonomy_ramp * float(cfg.get("family_loss_weight", 0.25)) * family_loss
        )
        oe_entropy_loss = self._oe_entropy_loss(outputs, batch["is_background"])
        loss_total = (
            float(cfg.get("binary_loss_weight", 1.0)) * binary_loss
            + taxonomy_loss
            + taxonomy_ramp * float(cfg.get("oe_entropy_weight", 0.05)) * oe_entropy_loss
            + self._oe_auxiliary_graph_anchor(outputs)
        )
        return {
            "loss_total": loss_total,
            "binary_loss": binary_loss,
            "taxonomy_loss": taxonomy_loss,
            "oe_entropy_loss": oe_entropy_loss,
            "species_loss": species_loss,
            "genus_loss": genus_loss,
            "family_loss": family_loss,
        }

    def _oe_auxiliary_graph_anchor(self, outputs: dict[str, Any]):
        anchor = outputs["binary_logits"].sum() * 0.0
        for key in ["species_logits", "genus_logits", "family_logits"]:
            anchor = anchor + outputs[key].sum() * 0.0
        return anchor

    def _taxonomy_weight_ramp(self) -> float:
        warmup_epochs = int(self.config["model"].get("taxonomy_warmup_epochs", 0))
        if warmup_epochs <= 0:
            return 1.0
        return min(1.0, float(int(self.current_epoch) + 1) / warmup_epochs)

    def _rank_loss(self, logits: Any, labels: Any):
        torch = require_torch()
        valid = labels >= 0
        if not bool(valid.any()):
            return logits.sum() * 0.0
        return self.taxonomy_loss_fn(logits[valid], labels[valid])

    def _oe_entropy_loss(self, outputs: dict[str, Any], is_background: Any):
        torch = require_torch()
        bg = is_background.bool()
        if not bool(bg.any()):
            return outputs["binary_logits"].sum() * 0.0
        losses = []
        for key in ["species_logits", "genus_logits", "family_logits"]:
            logits = outputs[key][bg]
            probs = torch.softmax(logits, dim=-1)
            entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)
            max_entropy = math.log(max(2, logits.shape[-1]))
            losses.append((1.0 - entropy / max_entropy).mean())
        return sum(losses) / len(losses)

    def _accumulate_validation_diagnostics(self, outputs: dict[str, Any], batch: dict[str, Any], losses: dict[str, Any]) -> None:
        labels = batch["labels"]
        batch_n = int(labels.numel())
        for name, key in [
            ("val_loss_total", "loss_total"),
            ("val_binary_loss", "binary_loss"),
            ("val_taxonomy_loss", "taxonomy_loss"),
            ("val_oe_entropy_loss", "oe_entropy_loss"),
        ]:
            self._add_val_sum(name, float(losses[key].detach().cpu()), batch_n)
        for rank, key in [("species", "species_logits"), ("genus", "genus_logits"), ("family", "family_logits")]:
            rank_labels = batch[f"{rank}_labels"]
            valid = rank_labels >= 0
            total = int(valid.sum().detach().cpu())
            if total:
                pred = outputs[key].argmax(dim=-1)
                correct = int((pred[valid] == rank_labels[valid]).sum().detach().cpu())
                self.val_sums[f"val_{rank}_correct"] = self.val_sums.get(f"val_{rank}_correct", 0.0) + correct
                self.val_sums[f"val_{rank}_n"] = self.val_sums.get(f"val_{rank}_n", 0.0) + total
        self._accumulate_entropy_metrics(outputs, batch["is_background"])

    def _accumulate_entropy_metrics(self, outputs: dict[str, Any], is_background: Any) -> None:
        torch = require_torch()
        bg = is_background.bool()
        in_domain = ~bg
        for mask, prefix in [(bg, "val_bg"), (in_domain, "val_in")]:
            count = int(mask.sum().detach().cpu())
            if not count:
                continue
            entropies = []
            max_probs = []
            for key in ["species_logits", "genus_logits", "family_logits"]:
                logits = outputs[key][mask]
                probs = torch.softmax(logits, dim=-1)
                entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)
                entropy = entropy / math.log(max(2, logits.shape[-1]))
                entropies.append(entropy)
                max_probs.append(probs.max(dim=-1).values)
            entropy_per_sample = torch.stack(entropies, dim=1).mean(dim=1)
            self.val_sums[f"{prefix}_taxonomy_entropy_sum"] = self.val_sums.get(f"{prefix}_taxonomy_entropy_sum", 0.0) + float(entropy_per_sample.sum().detach().cpu())
            self.val_sums[f"{prefix}_taxonomy_entropy_n"] = self.val_sums.get(f"{prefix}_taxonomy_entropy_n", 0.0) + count
            if prefix == "val_bg":
                high_conf = torch.stack(max_probs, dim=1).max(dim=1).values > 0.9
                self.val_sums["val_bg_taxonomy_high_conf"] = self.val_sums.get("val_bg_taxonomy_high_conf", 0.0) + int(high_conf.sum().detach().cpu())

    def _add_val_sum(self, name: str, value: float, count: int) -> None:
        self.val_sums[f"{name}_sum"] = self.val_sums.get(f"{name}_sum", 0.0) + value * count
        self.val_sums[f"{name}_n"] = self.val_sums.get(f"{name}_n", 0.0) + count

    def _validation_average_rows(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in ["val_loss_total", "val_binary_loss", "val_taxonomy_loss", "val_oe_entropy_loss"]:
            den = self.val_sums.get(f"{name}_n", 0.0)
            out[name] = self.val_sums.get(f"{name}_sum", 0.0) / den if den else ""
        for rank in ["species", "genus", "family"]:
            n = self.val_sums.get(f"val_{rank}_n", 0.0)
            out[f"val_{rank}_accuracy"] = self.val_sums.get(f"val_{rank}_correct", 0.0) / n if n else ""
            out[f"val_{rank}_n"] = int(n)
        for prefix, out_name in [("val_bg", "val_bg_taxonomy_entropy_mean"), ("val_in", "val_in_taxonomy_entropy_mean")]:
            n = self.val_sums.get(f"{prefix}_taxonomy_entropy_n", 0.0)
            out[out_name] = self.val_sums.get(f"{prefix}_taxonomy_entropy_sum", 0.0) / n if n else ""
        bg_n = self.val_sums.get("val_bg_taxonomy_entropy_n", 0.0)
        out["val_bg_taxonomy_high_conf_rate"] = self.val_sums.get("val_bg_taxonomy_high_conf", 0.0) / bg_n if bg_n else ""
        return out


def collate_ani_batch(items: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    torch = require_torch()
    batch = collate_ml_batch(items, config)
    batch["prefix_lengths"] = [int(item["prefix_length"]) for item in items]
    batch["is_background"] = torch.tensor([int(item.get("is_background", int(float(item.get("label", 0)) == 0))) for item in items], dtype=torch.bool)
    batch["species_labels"] = torch.tensor([int(item.get("species_id", -1) or -1) for item in items], dtype=torch.long)
    batch["genus_labels"] = torch.tensor([int(item.get("genus_id", -1) or -1) for item in items], dtype=torch.long)
    batch["family_labels"] = torch.tensor([int(item.get("family_id", -1) or -1) for item in items], dtype=torch.long)
    batch["negative_groups"] = [str(item.get("negative_group", "")) for item in items]
    return batch


def _sync_dist_metrics_enabled(config: dict[str, Any]) -> bool:
    return bool(config.get("training", {}).get("sync_dist_metrics", True))


def _rank_zero_only_metrics_enabled(config: dict[str, Any]) -> bool:
    return bool(config.get("training", {}).get("rank_zero_only_metrics", False))


def _suppress_sync_dist_recommendation_warnings(config: dict[str, Any]) -> None:
    if _sync_dist_metrics_enabled(config):
        return
    warnings.filterwarnings(
        "ignore",
        message=r"It is recommended to use `self\.log\(.*sync_dist=True\)` when logging on epoch level in distributed setting.*",
        category=UserWarning,
    )


def train_ani_cnn(
    config: dict[str, Any],
    resume_checkpoint: str | Path | None = None,
    init_checkpoint: str | Path | None = None,
) -> dict[str, str]:
    torch = require_torch()
    pl = require_lightning()
    from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
    from torch.utils.data import DataLoader

    from .ml_train import _build_logger, _finish_logger

    resume_path = Path(resume_checkpoint) if resume_checkpoint else None
    init_path = Path(init_checkpoint) if init_checkpoint else None
    if resume_path is not None and init_path is not None:
        raise RuntimeError("Use either --resume-checkpoint or --init-checkpoint, not both.")
    if resume_path is not None and not resume_path.exists():
        raise RuntimeError(f"Resume checkpoint does not exist: {resume_path}")
    if init_path is not None and not init_path.exists():
        raise RuntimeError(f"Init checkpoint does not exist: {init_path}")
    _suppress_sync_dist_recommendation_warnings(config)
    seed = int(config["training"].get("seed", config["project"].get("seed", 42)))
    pl.seed_everything(seed, workers=True)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision(str(config["training"].get("matmul_precision", "medium")))
    train_data = AniOnlineDataset(config)
    val_data = AniPrefixDataset(read_tsv(Path(config["data"]["manifest_dir"]) / "val_prefixes.tsv"))
    batch_size = int(config["training"]["batch_size"])
    num_workers = int(config["training"].get("num_workers", 0))
    persistent_workers = bool(config["training"].get("persistent_workers", num_workers > 0))
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=lambda items: collate_ani_batch(items, config),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=persistent_workers,
        worker_init_fn=_seed_ani_worker if num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=lambda items: collate_ani_batch(items, config),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=persistent_workers,
    )
    root = Path(config["outputs"]["root"])
    model_dir = ensure_dir(root / "models")
    log_dir = ensure_dir(root / "logs")
    ensure_dir(root / "metrics")
    model_name = str(config["model"]["name"])
    seed = int(config["training"]["seed"])
    save_top_k = int(config["training"].get("save_top_k", 1))
    checkpoint_kwargs: dict[str, Any] = {
        "dirpath": model_dir,
        "filename": f"{model_name}_seed{seed}_best",
        "save_top_k": save_top_k,
        "save_last": bool(config["training"].get("save_last", True)),
        "auto_insert_metric_name": False,
    }
    if save_top_k != 0:
        checkpoint_kwargs["monitor"] = str(config["training"].get("monitor", "val_adaptive_score"))
        checkpoint_kwargs["mode"] = str(config["training"].get("monitor_mode", "max"))
    checkpoint = ModelCheckpoint(**checkpoint_kwargs)
    callbacks: list[Any] = [checkpoint]
    patience = int(config["training"].get("early_stopping_patience", 0))
    if patience > 0:
        callbacks.append(EarlyStopping(monitor=str(config["training"].get("monitor", "val_adaptive_score")), mode=str(config["training"].get("monitor_mode", "max")), patience=patience))
    logger = _build_logger(config, log_dir)
    module = AniBinaryLightningModule(config)
    trainer_kwargs = {
        "max_epochs": int(config["training"]["epochs"]),
        "min_epochs": int(config["training"].get("min_epochs", 0)),
        "accelerator": config["training"].get("accelerator", "auto"),
        "devices": config["training"].get("devices", "auto"),
        "strategy": config["training"].get("strategy", "auto"),
        "precision": config["training"].get("precision", "32-true"),
        "logger": logger,
        "callbacks": callbacks,
        "default_root_dir": str(root),
        "log_every_n_steps": int(config["training"].get("log_every_n_steps", 50)),
        "num_sanity_val_steps": int(config["training"].get("num_sanity_val_steps", 0)),
        "gradient_clip_val": float(config["training"].get("gradient_clip_val", 0.0)),
    }
    if "use_distributed_sampler" in inspect.signature(pl.Trainer).parameters:
        trainer_kwargs["use_distributed_sampler"] = bool(config["training"].get("use_distributed_sampler", True))
    trainer = pl.Trainer(**trainer_kwargs)
    try:
        if init_path is not None:
            _load_init_checkpoint_weights(module, init_path)
        trainer.fit(module, train_loader, val_loader, ckpt_path=str(resume_path) if resume_path is not None else None)
        history_path = Path(config["outputs"]["root"]) / "metrics" / f"{model_name}_seed{seed}_val_by_epoch.tsv"
        final_path = model_dir / f"{model_name}_seed{seed}_final.ckpt"
        save_final = bool(config["training"].get("save_final_checkpoint", True))
        if save_final:
            # Lightning checkpoint saving may enter strategy-level synchronization in
            # DDP, so every rank must participate even though only rank zero writes.
            trainer.save_checkpoint(final_path)
        if trainer.is_global_zero:
            history_path = module.write_history()
        if not trainer.is_global_zero:
            return {}
        outputs = {"best_checkpoint": str(checkpoint.best_model_path), "history": str(history_path)}
        if save_final:
            outputs["final_checkpoint"] = str(final_path)
        return outputs
    finally:
        _shutdown_dataloader_workers(train_loader)
        _shutdown_dataloader_workers(val_loader)
        _finish_logger(logger, enabled=bool(getattr(trainer, "is_global_zero", _distributed_rank() == 0)))


def _load_init_checkpoint_weights(module: Any, init_checkpoint: str | Path) -> None:
    torch = require_torch()
    path = Path(init_checkpoint)
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    state_dict = checkpoint.get("state_dict") if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(state_dict, dict):
        raise RuntimeError(f"Init checkpoint does not contain a state_dict: {path}")
    current = module.state_dict()
    loadable: dict[str, Any] = {}
    mismatched: list[str] = []
    for key, value in state_dict.items():
        if key not in current:
            continue
        if tuple(value.shape) != tuple(current[key].shape):
            mismatched.append(f"{key}: checkpoint={tuple(value.shape)} current={tuple(current[key].shape)}")
            continue
        loadable[key] = value
    if mismatched:
        preview = "; ".join(mismatched[:8])
        extra = f"; ... {len(mismatched) - 8} more" if len(mismatched) > 8 else ""
        raise RuntimeError(f"Init checkpoint has incompatible tensor shapes: {preview}{extra}")
    if not loadable:
        raise RuntimeError(f"Init checkpoint has no compatible tensors for this model: {path}")
    result = module.load_state_dict(loadable, strict=False)
    if _distributed_rank() == 0:
        print(
            f"Loaded {len(loadable)} tensors from init checkpoint {path} "
            f"(missing={len(result.missing_keys)} unexpected={len(result.unexpected_keys)})",
            flush=True,
        )


def _shutdown_dataloader_workers(loader: Any) -> None:
    try:
        iterator = getattr(loader, "_iterator", None)
        shutdown = getattr(iterator, "_shutdown_workers", None)
        if callable(shutdown):
            shutdown()
        if hasattr(loader, "_iterator"):
            loader._iterator = None
    except Exception:
        pass


def _seed_ani_worker(worker_id: int) -> None:
    torch = require_torch()
    info = torch.utils.data.get_worker_info()
    dataset = info.dataset if info is not None else None
    if hasattr(dataset, "reseed_worker"):
        dataset.reseed_worker(worker_id)


def select_adaptive_thresholds(rows: list[dict[str, Any]], config: dict[str, Any]) -> tuple[dict[int, float], list[dict[str, Any]]]:
    thresholds = _threshold_grid(config)
    min_rejection = float(config.get("evaluation", {}).get("min_background_rejection", 0.99))
    out: dict[int, float] = {}
    table: list[dict[str, Any]] = []
    for prefix in sorted({int(row["prefix_length"]) for row in rows}):
        part = [row for row in rows if int(row["prefix_length"]) == prefix]
        scored = [_threshold_metrics(part, threshold, min_rejection) for threshold in thresholds]
        eligible = [row for row in scored if float(row["background_rejection"]) >= min_rejection]
        if eligible:
            best = max(eligible, key=lambda row: (float(row["viral_recall"]), float(row["background_rejection"]), float(row["threshold"])))
            rule = f"max_viral_recall_with_background_rejection_ge_{min_rejection}"
        else:
            best = max(scored, key=lambda row: (float(row["score"]), float(row["viral_recall"]), float(row["background_rejection"])))
            rule = "fallback_weighted_score"
        out[prefix] = float(best["threshold"])
        table.append({"prefix_length": prefix, **best, "selection_rule": rule})
    return out, table


def _threshold_grid(config: dict[str, Any]) -> list[float]:
    evaluation = config.get("evaluation", {})
    if "threshold_grid" in evaluation:
        return sorted({float(x) for x in evaluation.get("threshold_grid", [])})
    ranges = evaluation.get("threshold_grid_ranges")
    if ranges:
        values: set[float] = set()
        for item in ranges:
            start = float(item.get("start", 0.0))
            stop = float(item.get("stop", 1.0))
            step = float(item.get("step", 0.01))
            if step <= 0:
                raise RuntimeError(f"threshold_grid_ranges step must be > 0: {item}")
            current = start
            # Include stop despite floating point drift.
            while current <= stop + step / 2:
                values.add(round(min(max(current, 0.0), 1.0), 6))
                current += step
        return sorted(values)
    return [i / 100.0 for i in range(101)]


def _threshold_metrics(rows: list[dict[str, Any]], threshold: float, min_rejection: float) -> dict[str, Any]:
    viral = [row for row in rows if int(row["label"]) == 1]
    background = [row for row in rows if int(row["label"]) == 0]
    viral_kept = sum(1 for row in viral if float(row["probability"]) >= threshold)
    background_rejected = sum(1 for row in background if float(row["probability"]) < threshold)
    viral_recall = viral_kept / len(viral) if viral else 0.0
    background_rejection = background_rejected / len(background) if background else 0.0
    if background_rejection >= min_rejection:
        score = viral_recall
    else:
        score = 0.7 * viral_recall + 0.3 * background_rejection
    return {
        "threshold": f"{threshold:.6f}",
        "viral_recall": f"{viral_recall:.6f}",
        "background_rejection": f"{background_rejection:.6f}",
        "score": f"{score:.6f}",
        "n_viral": len(viral),
        "n_background": len(background),
    }


def _prefix_validation_history(table: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in table:
        prefix = int(row["prefix_length"])
        out[f"val_viral_recall_{prefix}"] = float(row["viral_recall"])
        out[f"val_background_rejection_{prefix}"] = float(row["background_rejection"])
        out[f"val_threshold_{prefix}"] = float(row["threshold"])
    return out


def _weighted_adaptive_metrics(table: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, float]:
    weights = _adaptive_prefix_weights(table, config)
    return {
        "val_weighted_adaptive_score": sum(weights[int(row["prefix_length"])] * float(row["score"]) for row in table),
        "val_weighted_viral_recall": sum(weights[int(row["prefix_length"])] * float(row["viral_recall"]) for row in table),
        "val_weighted_background_rejection": sum(weights[int(row["prefix_length"])] * float(row["background_rejection"]) for row in table),
    }


def _strict_recall_at_background_rejection_metrics(table: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, float]:
    min_rejection = float(config.get("evaluation", {}).get("min_background_rejection", 0.99))
    by_prefix = {int(row["prefix_length"]): row for row in table}
    prefixes = _selection_prefixes_from_table(table, config)
    gated_recalls = [
        _strict_recall_for_prefix(by_prefix, prefix, min_rejection)
        for prefix in prefixes
    ]
    baselines = _minimap2_recall_baseline(config, prefixes)
    margins = [recall - baselines.get(prefix, 0.0) for prefix, recall in zip(prefixes, gated_recalls)]
    long_prefixes = _selection_long_prefixes(prefixes, config)
    long_recalls = [
        _strict_recall_for_prefix(by_prefix, prefix, min_rejection)
        for prefix in long_prefixes
    ]
    mean_recall = sum(gated_recalls) / len(gated_recalls) if gated_recalls else 0.0
    min_recall = min(gated_recalls) if gated_recalls else 0.0
    long_mean = sum(long_recalls) / len(long_recalls) if long_recalls else 0.0
    margin_mean = sum(margins) / len(margins) if margins else 0.0
    out = {
        "val_recall_at_br99_mean_equal": mean_recall,
        "val_recall_at_br99_min": min_recall,
        "val_recall_at_br99_long_mean": long_mean,
        "val_br99_overall_score": _br99_overall_score(mean_recall, min_recall, long_mean),
        "val_br99_recall_mean": mean_recall,
        "val_br99_min_prefix_recall": min_recall,
        "val_br99_minimap2_margin_mean": margin_mean,
        "val_br99_paper_score": _br99_paper_score(mean_recall, min_recall, margin_mean),
    }
    for prefix, recall in zip(prefixes, gated_recalls):
        row = by_prefix.get(prefix, {})
        out[f"val_br99_recall_{prefix}"] = recall
        out[f"val_br99_background_rejection_{prefix}"] = float(row.get("background_rejection", 0.0) or 0.0)
        out[f"val_br99_minimap2_margin_{prefix}"] = recall - baselines.get(prefix, 0.0)
    return out


def _strict_recall_for_prefix(by_prefix: dict[int, dict[str, Any]], prefix: int, min_rejection: float) -> float:
    row = by_prefix.get(int(prefix))
    if row is None:
        return 0.0
    if float(row.get("background_rejection", 0.0)) < min_rejection:
        return 0.0
    return float(row.get("viral_recall", 0.0))


def _br99_overall_score(mean_recall: float, min_recall: float, long_mean: float) -> float:
    return 0.45 * float(mean_recall) + 0.25 * float(min_recall) + 0.30 * float(long_mean)


def _br99_paper_score(mean_recall: float, min_recall: float, margin_mean: float) -> float:
    return 0.45 * float(mean_recall) + 0.25 * float(min_recall) + 0.30 * float(margin_mean)


def _minimap2_recall_baseline(config: dict[str, Any], prefixes: list[int]) -> dict[int, float]:
    cfg = config.get("evaluation", {}).get("minimap2_recall_baseline", {})
    if not cfg:
        cfg = config.get("minimap2_recall_baseline", {})
    out: dict[int, float] = {}
    if isinstance(cfg, dict):
        for prefix in prefixes:
            value = cfg.get(prefix, cfg.get(str(prefix), 0.0))
            try:
                out[int(prefix)] = float(value)
            except (TypeError, ValueError):
                out[int(prefix)] = 0.0
    return out


def _selection_prefixes_from_table(table: list[dict[str, Any]], config: dict[str, Any]) -> list[int]:
    configured = config.get("evaluation", {}).get("selection_prefixes")
    if not configured:
        configured = config.get("selection_prefixes")
    if configured:
        return [int(prefix) for prefix in configured]
    return sorted({int(row["prefix_length"]) for row in table})


def _selection_long_prefixes(prefixes: list[int], config: dict[str, Any]) -> list[int]:
    configured = config.get("evaluation", {}).get("selection_long_prefixes")
    if not configured:
        configured = config.get("selection_long_prefixes")
    if configured:
        return [int(prefix) for prefix in configured]
    long = [prefix for prefix in prefixes if prefix >= 1200]
    return long if long else prefixes


def _adaptive_prefix_weights(table: list[dict[str, Any]], config: dict[str, Any]) -> dict[int, float]:
    prefixes = [int(row["prefix_length"]) for row in table]
    cfg = config.get("evaluation", {}).get("adaptive_score_prefix_weights", {})
    raw: dict[int, float] = {}
    if isinstance(cfg, dict):
        for prefix in prefixes:
            value = cfg.get(prefix, cfg.get(str(prefix), 0.0))
            try:
                raw[prefix] = max(0.0, float(value))
            except (TypeError, ValueError):
                raw[prefix] = 0.0
    if not raw or sum(raw.values()) <= 0:
        raw = {prefix: 1.0 for prefix in prefixes}
    total = sum(raw.get(prefix, 0.0) for prefix in prefixes)
    if total <= 0:
        return {prefix: 1.0 / len(prefixes) for prefix in prefixes}
    return {prefix: raw.get(prefix, 0.0) / total for prefix in prefixes}


def _rank_score(metrics: dict[str, float]) -> float:
    values = [float(metrics.get(name, float("nan"))) for name in ["val_auroc", "val_auprc"]]
    finite = [value for value in values if math.isfinite(value)]
    return sum(finite) / len(finite) if finite else 0.0


def _background_rejection_for_group(rows: list[dict[str, Any]], thresholds: dict[int, float], group: str) -> float | str:
    background = [
        row
        for row in rows
        if int(row["label"]) == 0 and str(row.get("negative_group", "")) == group
    ]
    if not background:
        return ""
    rejected = sum(1 for row in background if float(row["probability"]) < thresholds.get(int(row["prefix_length"]), 0.5))
    return rejected / len(background)


def _family_out_monitor_family_name(config: dict[str, Any]) -> str:
    value = _clean_taxon(config.get("data", {}).get("taxonomic_holdout", {}).get("test_value", ""))
    if not value:
        path_value = str(config.get("data", {}).get("dataset_truth_paths", {}).get("family_out", ""))
        parts = [part for part in Path(path_value).parts if part and part not in {"/", "family_out_truth.csv"}]
        if "family_out" in parts:
            index = parts.index("family_out")
            if index + 1 < len(parts):
                value = parts[index + 1]
    return _metric_name_token(value) if value else ""


def _metric_name_token(value: str) -> str:
    token = "".join(char if char.isalnum() else "_" for char in str(value).strip())
    token = "_".join(part for part in token.split("_") if part)
    return token


def _family_out_monitor_metrics(rows: list[dict[str, Any]], thresholds: dict[int, float], family: str = "") -> dict[str, Any]:
    metrics: dict[str, Any] = {
        f"test_family_out_n_{prefix}": 0
        for prefix in ANI_PREFIX_HISTORY_LENGTHS
    }
    family_token = _metric_name_token(family)
    if family_token:
        for prefix in ANI_PREFIX_HISTORY_LENGTHS:
            metrics[f"test_family_out_viral_{family_token}_n_{prefix}"] = 0
    recalls: list[float] = []
    for prefix in ANI_PREFIX_HISTORY_LENGTHS:
        prefix_rows = [row for row in rows if int(row.get("prefix_length", 0) or 0) == prefix]
        viral = [row for row in prefix_rows if int(row.get("label", 1)) == 1]
        metrics[f"test_family_out_n_{prefix}"] = len(viral)
        if family_token:
            metrics[f"test_family_out_viral_{family_token}_n_{prefix}"] = len(viral)
        if not viral:
            continue
        threshold = float(thresholds.get(prefix, 0.5))
        kept = sum(1 for row in viral if float(row.get("probability", 0.0)) >= threshold)
        recall = kept / len(viral)
        recalls.append(recall)
        metrics[f"test_family_out_viral_recall_{prefix}"] = recall
        metrics[f"test_family_out_probability_mean_{prefix}"] = sum(float(row.get("probability", 0.0)) for row in viral) / len(viral)
        if family_token:
            metrics[f"test_family_out_viral_{family_token}_recall_{prefix}"] = recall
            metrics[f"test_family_out_viral_{family_token}_probability_mean_{prefix}"] = metrics[f"test_family_out_probability_mean_{prefix}"]
    if recalls:
        metrics["test_family_out_viral_recall_mean"] = sum(recalls) / len(recalls)
        if family_token:
            metrics[f"test_family_out_viral_{family_token}_recall_mean"] = metrics["test_family_out_viral_recall_mean"]
    return metrics


def _binary_metrics_from_probability_rows(rows: list[dict[str, Any]], thresholds: dict[int, float]) -> dict[str, float]:
    labels = [int(row["label"]) for row in rows]
    scores = [float(row["probability"]) for row in rows]
    preds = [int(score >= thresholds.get(int(row["prefix_length"]), 0.5)) for row, score in zip(rows, scores)]
    tp = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 1)
    tn = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 0)
    fp = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    auroc, auprc = _ranking_metrics(labels, scores)
    return {
        "val_auroc": auroc,
        "val_auprc": auprc,
        "val_precision": precision,
        "val_f1": f1,
        "val_balanced_accuracy": (recall + specificity) / 2.0,
    }


def _ranking_metrics(labels: list[int], scores: list[float]) -> tuple[float, float]:
    if len(set(labels)) < 2:
        return float("nan"), float("nan")
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score

        return float(roc_auc_score(labels, scores)), float(average_precision_score(labels, scores))
    except Exception:
        return _auroc_from_ranks(labels, scores), _average_precision(labels, scores)


def _auroc_from_ranks(labels: list[int], scores: list[float]) -> float:
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if not n_pos or not n_neg:
        return float("nan")
    sorted_pairs = sorted(zip(scores, labels), key=lambda item: item[0])
    rank_sum = 0.0
    index = 0
    while index < len(sorted_pairs):
        end = index + 1
        while end < len(sorted_pairs) and sorted_pairs[end][0] == sorted_pairs[index][0]:
            end += 1
        average_rank = (index + 1 + end) / 2.0
        rank_sum += sum(label for _, label in sorted_pairs[index:end]) * average_rank
        index = end
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _average_precision(labels: list[int], scores: list[float]) -> float:
    n_pos = sum(labels)
    if not n_pos:
        return float("nan")
    tp = 0
    fp = 0
    prev_recall = 0.0
    ap = 0.0
    for _, label in sorted(zip(scores, labels), key=lambda item: item[0], reverse=True):
        if label:
            tp += 1
        else:
            fp += 1
        recall = tp / n_pos
        precision = tp / (tp + fp)
        ap += precision * (recall - prev_recall)
        prev_recall = recall
    return ap


def eval_ani_cnn(config: dict[str, Any], checkpoint: str | Path, datasets: list[str], device: str | None = None, batch_size: int | None = None) -> dict[str, str]:
    pred_dir = ensure_dir(Path(config["outputs"]["root"]) / "predictions")
    metrics_dir = ensure_dir(Path(config["outputs"]["root"]) / "metrics")
    val_rows, val_speed = predict_ani_dataset(config, checkpoint, "val", device=device, batch_size=batch_size)
    threshold_policies = _threshold_policy_specs(config)
    thresholds_by_suffix: dict[str, dict[int, float]] = {}
    written: dict[str, str] = {}
    for suffix, min_rejection in threshold_policies:
        policy_config = _config_with_background_rejection(config, min_rejection)
        thresholds, threshold_rows = select_adaptive_thresholds(val_rows, policy_config)
        thresholds_by_suffix[suffix] = thresholds
        threshold_path = metrics_dir / f"{config['model']['name']}_thresholds{_policy_file_suffix(suffix)}.csv"
        _write_csv(threshold_path, threshold_rows, THRESHOLD_FIELDS)
        written[f"thresholds{_output_key_suffix(suffix)}"] = str(threshold_path)
    speed_rows = [val_speed]
    for dataset in datasets:
        rows, speed = predict_ani_dataset(config, checkpoint, dataset, device=device, batch_size=batch_size)
        for suffix, thresholds in thresholds_by_suffix.items():
            finalized = _apply_thresholds(rows, thresholds)
            pred_path = pred_dir / f"{dataset}_{config['model']['name']}_predictions{_policy_file_suffix(suffix)}.tsv"
            write_tsv(pred_path, finalized, PREDICTION_FIELDS)
            metrics_path = metrics_dir / f"{dataset}_{config['model']['name']}_metrics{_policy_file_suffix(suffix)}.csv"
            _write_csv(metrics_path, _metrics_by_prefix(finalized, dataset), METRIC_FIELDS)
            written[f"{dataset}_predictions{_output_key_suffix(suffix)}"] = str(pred_path)
            written[f"{dataset}_metrics{_output_key_suffix(suffix)}"] = str(metrics_path)
        speed_rows.append(speed)
    speed_path = metrics_dir / f"{config['model']['name']}_speed.csv"
    _write_csv(speed_path, speed_rows, SPEED_FIELDS)
    written["speed"] = str(speed_path)
    return written


def _threshold_policy_specs(config: dict[str, Any]) -> list[tuple[str, float]]:
    default = float(config.get("evaluation", {}).get("min_background_rejection", 0.99))
    specs = [("", default)]
    configured = config.get("evaluation", {}).get("comparison_background_rejections", COMPARISON_BACKGROUND_REJECTIONS)
    for value in configured:
        min_rejection = float(value)
        if abs(min_rejection - default) < 1e-9:
            continue
        suffix = _background_rejection_suffix(min_rejection)
        if suffix not in {item[0] for item in specs}:
            specs.append((suffix, min_rejection))
    return specs


def _config_with_background_rejection(config: dict[str, Any], min_rejection: float) -> dict[str, Any]:
    policy_config = deepcopy(config)
    policy_config.setdefault("evaluation", {})["min_background_rejection"] = float(min_rejection)
    return policy_config


def _background_rejection_suffix(min_rejection: float) -> str:
    return f"br{int(round(float(min_rejection) * 100))}"


def _policy_file_suffix(suffix: str) -> str:
    return f"_{suffix}" if suffix else ""


def _output_key_suffix(suffix: str) -> str:
    return f"_{suffix}" if suffix else ""


def predict_ani_dataset(config: dict[str, Any], checkpoint: str | Path, dataset: str, device: str | None = None, batch_size: int | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    torch = require_torch()
    chosen_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    module = AniBinaryLightningModule.load_from_checkpoint(str(checkpoint), config=config, map_location=chosen_device)
    module.to(chosen_device)
    module.eval()
    rows = _dataset_rows(config, dataset)
    effective_batch_size = int(batch_size or config.get("evaluation", {}).get("batch_size", config["training"]["batch_size"]))
    print(f"Predicting ANI CNN {dataset}: {len(rows)} prefixes batch_size={effective_batch_size} device={chosen_device}", flush=True)
    out: list[dict[str, Any]] = []
    feature_seconds = 0.0
    forward_seconds = 0.0
    total_start = time.perf_counter()
    if chosen_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(chosen_device)
    with torch.no_grad():
        for batch_index, start in enumerate(range(0, len(rows), effective_batch_size), start=1):
            chunk = rows[start : start + effective_batch_size]
            t0 = time.perf_counter()
            batch = tensorize_batch(chunk, config["model"]["type"], config["model"])
            batch["prefix_lengths"] = [int(item["prefix_length"]) for item in chunk]
            batch = {key: value.to(chosen_device) if hasattr(value, "to") else value for key, value in batch.items()}
            if chosen_device.type == "cuda":
                torch.cuda.synchronize(chosen_device)
            feature_seconds += time.perf_counter() - t0
            t1 = time.perf_counter()
            logits = module(batch)
            probs = torch.sigmoid(logits)
            if chosen_device.type == "cuda":
                torch.cuda.synchronize(chosen_device)
            forward_seconds += time.perf_counter() - t1
            for row, logit, prob in zip(chunk, logits.detach().cpu().tolist(), probs.detach().cpu().tolist()):
                out.append(
                    {
                        "method": config["model"]["name"],
                        "read_id": row.get("read_id", ""),
                        "dataset": row.get("dataset", dataset),
                        "source_accession": row.get("source_accession", ""),
                        "source_class": row.get("source_class", ""),
                        "negative_group": row.get("negative_group", ""),
                        "species": row.get("species", "unknown"),
                        "genus": row.get("genus", "unknown"),
                        "family": row.get("family", "unknown"),
                        "prefix_length": int(row["prefix_length"]),
                        "ani_to_nearest_index": row.get("ani_to_nearest_index", ""),
                        "ani_bin": row.get("ani_bin", ""),
                        "label": int(row["label"]),
                        "logit": float(logit),
                        "probability": float(prob),
                    }
                )
            if batch_index % 25 == 0:
                print(f"  {dataset}: {min(start + effective_batch_size, len(rows))}/{len(rows)}", flush=True)
    total_seconds = time.perf_counter() - total_start
    num_bases = sum(len(row.get("sequence", "")) for row in rows)
    reads_per_second = len(rows) / total_seconds if total_seconds else 0.0
    gpu_memory_gb = torch.cuda.max_memory_allocated(chosen_device) / 1e9 if chosen_device.type == "cuda" else 0.0
    speed = {
        "model": config["model"]["name"],
        "dataset": dataset,
        "num_reads": len(rows),
        "num_bases": num_bases,
        "batch_size": effective_batch_size,
        "device": str(chosen_device),
        "feature_extraction_seconds": f"{feature_seconds:.6f}",
        "model_forward_seconds": f"{forward_seconds:.6f}",
        "total_seconds": f"{total_seconds:.6f}",
        "reads_per_second": f"{reads_per_second:.3f}",
        "bases_per_second": f"{(num_bases / total_seconds) if total_seconds else 0.0:.3f}",
        "estimated_ms_per_read": f"{(1000.0 / reads_per_second) if reads_per_second else 0.0:.6f}",
        "gpu_memory_gb": f"{gpu_memory_gb:.6f}",
    }
    return out, speed


def _dataset_rows(config: dict[str, Any], dataset: str) -> list[dict[str, Any]]:
    if dataset == "val":
        return [dict(row, label=int(row["label"])) for row in read_tsv(Path(config["data"]["manifest_dir"]) / "val_prefixes.tsv")]
    custom_paths = config.get("data", {}).get("dataset_truth_paths", {})
    path = Path(custom_paths.get(dataset, Path(config["data"]["reads_dir"]) / f"{dataset}_truth.csv"))
    taxonomy = _build_taxonomy_context(config)
    rows = [
        _with_taxonomy_labels(_truth_to_prefix_row(row, 1 if row.get("source_class") == POSITIVE_CLASS else 0), taxonomy)
        for row in _read_csv(path)
    ]
    return rows


def _apply_thresholds(rows: list[dict[str, Any]], thresholds: dict[int, float]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        threshold = thresholds.get(int(row["prefix_length"]), 0.5)
        out.append({**row, "threshold": threshold, "decision": int(float(row["probability"]) >= threshold)})
    return out


def _metrics_by_prefix(rows: list[dict[str, Any]], dataset: str) -> list[dict[str, Any]]:
    return [_metric_for_rows(dataset, prefix, [row for row in rows if int(row["prefix_length"]) == prefix]) for prefix in sorted({int(row["prefix_length"]) for row in rows})]


def _metric_for_rows(dataset: str, prefix: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    viral = [row for row in rows if int(row["label"]) == 1]
    background = [row for row in rows if int(row["label"]) == 0]
    viral_kept = sum(int(row["decision"]) for row in viral)
    background_rejected = sum(1 - int(row["decision"]) for row in background)
    total_kept = sum(int(row["decision"]) for row in rows)
    viral_fraction_before = len(viral) / len(rows) if rows else 0.0
    viral_fraction_after = viral_kept / total_kept if total_kept else 0.0
    return {
        "dataset": dataset,
        "prefix_length": prefix,
        "n": len(rows),
        "viral_input": len(viral),
        "viral_kept": viral_kept,
        "background_input": len(background),
        "background_rejected": background_rejected,
        "viral_recall": f"{(viral_kept / len(viral)) if viral else 0.0:.6f}",
        "false_viral_rejection_rate": f"{(1.0 - viral_kept / len(viral)) if viral else 0.0:.6f}",
        "background_rejection": f"{(background_rejected / len(background)) if background else 0.0:.6f}",
        "viral_fraction_before": f"{viral_fraction_before:.8f}",
        "viral_fraction_after": f"{viral_fraction_after:.8f}",
        "enrichment_factor": f"{(viral_fraction_after / viral_fraction_before) if viral_fraction_before else 0.0:.6f}",
        "total_kept_fraction": f"{(total_kept / len(rows)) if rows else 0.0:.8f}",
    }


def compare_ani_cnn_minimap2(
    config: dict[str, Any],
    ml_config: dict[str, Any],
    checkpoint: str | Path,
    plot: bool = False,
    device: str | None = None,
    batch_size: int | None = None,
    reuse_ml_predictions: bool = False,
    include_hybrid: bool = False,
    hybrid_index_variants: list[str] | None = None,
) -> dict[str, str]:
    return compare_ani_cnn_minimap2_many(
        config,
        [ml_config],
        [checkpoint],
        plot=plot,
        device=device,
        batch_size=batch_size,
        reuse_ml_predictions=reuse_ml_predictions,
        include_hybrid=include_hybrid,
        hybrid_index_variants=hybrid_index_variants,
    )


def compare_ani_cnn_minimap2_many(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    checkpoints: list[str | Path | None] | None = None,
    plot: bool = False,
    device: str | None = None,
    batch_size: int | None = None,
    reuse_ml_predictions: bool = False,
    include_hybrid: bool = False,
    hybrid_index_variants: list[str] | None = None,
) -> dict[str, str]:
    checkpoints = checkpoints or [None] * len(ml_configs)
    if len(checkpoints) != len(ml_configs):
        raise RuntimeError("--checkpoints must have the same number of entries as --ml-configs.")
    for ml_config, checkpoint in zip(ml_configs, checkpoints):
        checkpoint = checkpoint or _default_checkpoint_path(ml_config)
        if not reuse_ml_predictions:
            eval_ani_cnn(ml_config, checkpoint, ANI_COMPARISON_DATASETS, device=device, batch_size=batch_size)
    results_dir = ensure_dir(Path("results/ml_ani_benchmark_comparison"))
    hybrid_index_variants = hybrid_index_variants or ["minus_test"]
    outputs: dict[str, str] = {}
    if include_hybrid:
        outputs.update(_write_ani_hybrid_outputs(config, ml_configs, results_dir, "", hybrid_index_variants))
    summary = _combined_summary(
        config,
        ml_configs,
        include_hybrid=include_hybrid,
        hybrid_results_dir=results_dir,
        hybrid_index_variants=hybrid_index_variants,
    )
    summary_path = results_dir / "adaptive_sampling_summary.csv"
    _write_csv(summary_path, summary, SUMMARY_FIELDS)
    outputs["summary"] = str(summary_path)
    for suffix, _min_rejection in _comparison_threshold_policy_specs(ml_configs):
        if include_hybrid:
            outputs.update(_write_ani_hybrid_outputs(config, ml_configs, results_dir, suffix, hybrid_index_variants))
        policy_summary = _combined_summary(
            config,
            ml_configs,
            policy_suffix=suffix,
            include_hybrid=include_hybrid,
            hybrid_results_dir=results_dir,
            hybrid_index_variants=hybrid_index_variants,
        )
        policy_summary_path = results_dir / f"adaptive_sampling_summary{_policy_file_suffix(suffix)}.csv"
        _write_csv(policy_summary_path, policy_summary, SUMMARY_FIELDS)
        outputs[f"summary_{suffix}"] = str(policy_summary_path)
    if plot:
        outputs.update(
            _plot_comparison(
                results_dir,
                config,
                ml_configs,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
            )
        )
    return outputs


def _default_checkpoint_path(ml_config: dict[str, Any]) -> Path:
    model_name = str(ml_config["model"]["name"])
    seed = int(ml_config["training"]["seed"])
    return Path(ml_config["outputs"]["root"]) / "models" / f"{model_name}_seed{seed}_best.ckpt"


def _comparison_threshold_policy_specs(ml_configs: list[dict[str, Any]]) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    seen: set[str] = set()
    for ml_config in ml_configs:
        for suffix, min_rejection in _threshold_policy_specs(ml_config):
            if not suffix or suffix in seen:
                continue
            seen.add(suffix)
            out.append((suffix, min_rejection))
    return out


def _combined_summary(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    policy_suffix: str = "",
    include_hybrid: bool = False,
    hybrid_results_dir: str | Path | None = None,
    hybrid_index_variants: list[str] | None = None,
) -> list[dict[str, Any]]:
    rows = []
    minimap2_summary = _read_minimap2_policy_csv(config, "adaptive_sampling_poc_summary", policy_suffix)
    rows.extend({**row, "method": row["index_variant"]} for row in minimap2_summary)
    for ml_config in ml_configs:
        cnn_metrics = _read_csv(Path(ml_config["outputs"]["root"]) / "metrics" / f"wastewater_mixture_{ml_config['model']['name']}_metrics{_policy_file_suffix(policy_suffix)}.csv")
        speed_rows = _read_csv(Path(ml_config["outputs"]["root"]) / "metrics" / f"{ml_config['model']['name']}_speed.csv")
        speed = next((row for row in speed_rows if row.get("dataset") == "wastewater_mixture"), {})
        for row in cnn_metrics:
            rows.append(
                {
                    "method": ml_config["model"]["name"],
                    "prefix_length": row["prefix_length"],
                    "viral_recall": row["viral_recall"],
                    "false_viral_rejection_rate": row["false_viral_rejection_rate"],
                    "background_rejection": row["background_rejection"],
                    "viral_fraction_before": row["viral_fraction_before"],
                    "viral_fraction_after": row["viral_fraction_after"],
                    "enrichment_factor": row["enrichment_factor"],
                    "total_kept_fraction": row["total_kept_fraction"],
                    "reads_per_second": speed.get("reads_per_second", ""),
                    "estimated_ms_per_read": speed.get("estimated_ms_per_read", ""),
                }
            )
    if include_hybrid:
        if hybrid_results_dir is None:
            raise RuntimeError("hybrid_results_dir is required when include_hybrid=True.")
        rows.extend(_hybrid_summary_rows(Path(hybrid_results_dir), ml_configs, policy_suffix, hybrid_index_variants or ["minus_test"]))
    return rows


def _write_ani_hybrid_outputs(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    results_dir: Path,
    policy_suffix: str,
    hybrid_index_variants: list[str],
) -> dict[str, str]:
    pred_dir = ensure_dir(results_dir / "predictions")
    rescue_rows: list[dict[str, Any]] = []
    speed_rows: list[dict[str, Any]] = []
    outputs: dict[str, str] = {}
    for ml_config in ml_configs:
        model_name = str(ml_config["model"]["name"])
        for index_variant in hybrid_index_variants:
            method = _hybrid_method_name(index_variant, model_name)
            for dataset in ANI_COMPARISON_DATASETS:
                minimap2_rows = _read_minimap2_hybrid_predictions(config, index_variant, dataset, policy_suffix)
                cnn_rows = _read_cnn_hybrid_predictions(ml_config, dataset, policy_suffix)
                hybrid_rows = _build_ani_hybrid_predictions(minimap2_rows, cnn_rows, model_name, index_variant)
                pred_path = _hybrid_prediction_path(results_dir, dataset, method, policy_suffix)
                write_tsv(pred_path, hybrid_rows, HYBRID_PREDICTION_FIELDS)
                outputs[f"{dataset}_{method}_hybrid_predictions{_output_key_suffix(policy_suffix)}"] = str(pred_path)
                rescue_rows.extend(_hybrid_rescue_rows(method, index_variant, model_name, dataset, hybrid_rows))
                speed_rows.append(_hybrid_speed_row(config, ml_config, method, index_variant, model_name, dataset, hybrid_rows, policy_suffix))
    rescue_path = results_dir / f"hybrid_rescue_summary{_policy_file_suffix(policy_suffix)}.csv"
    speed_path = results_dir / f"hybrid_operational_speed{_policy_file_suffix(policy_suffix)}.csv"
    _write_csv(rescue_path, rescue_rows, HYBRID_RESCUE_FIELDS)
    _write_csv(speed_path, speed_rows, HYBRID_SPEED_FIELDS)
    outputs[f"hybrid_rescue{_output_key_suffix(policy_suffix)}"] = str(rescue_path)
    outputs[f"hybrid_speed{_output_key_suffix(policy_suffix)}"] = str(speed_path)
    return outputs


def _build_ani_hybrid_predictions(
    minimap2_rows: list[dict[str, str]],
    cnn_rows: list[dict[str, str]],
    cnn_model: str,
    index_variant: str,
) -> list[dict[str, Any]]:
    minimap2_by_key = _unique_rows_by_hybrid_key(minimap2_rows, "minimap2")
    cnn_by_key = _unique_rows_by_hybrid_key(cnn_rows, "CNN")
    missing_cnn = sorted(set(minimap2_by_key) - set(cnn_by_key))
    missing_minimap2 = sorted(set(cnn_by_key) - set(minimap2_by_key))
    if missing_cnn or missing_minimap2:
        examples = missing_cnn[:3] + missing_minimap2[:3]
        rendered = ", ".join("|".join(map(str, key)) for key in examples)
        raise RuntimeError(
            "Hybrid prediction inputs do not have matching dataset/read_id/prefix_length keys. "
            f"missing_cnn={len(missing_cnn)} missing_minimap2={len(missing_minimap2)} examples={rendered}"
        )

    method = _hybrid_method_name(index_variant, cnn_model)
    out: list[dict[str, Any]] = []
    for mm_row in minimap2_rows:
        cnn_row = cnn_by_key[_hybrid_key(mm_row)]
        mm_decision = _coerce_int(mm_row.get("decision", 0))
        cnn_decision = _coerce_int(cnn_row.get("decision", 0))
        label = 1 if mm_row.get("source_class") == POSITIVE_CLASS else 0
        rescued = int(mm_decision == 0 and cnn_decision == 1)
        out.append(
            {
                "method": method,
                "index_variant": index_variant,
                "cnn_model": cnn_model,
                "read_id": mm_row.get("read_id", ""),
                "dataset": mm_row.get("dataset", cnn_row.get("dataset", "")),
                "source_accession": mm_row.get("source_accession", cnn_row.get("source_accession", "")),
                "source_class": mm_row.get("source_class", cnn_row.get("source_class", "")),
                "negative_group": mm_row.get("negative_group", cnn_row.get("negative_group", "")),
                "species": mm_row.get("species", cnn_row.get("species", "")),
                "genus": mm_row.get("genus", cnn_row.get("genus", "")),
                "family": mm_row.get("family", cnn_row.get("family", "")),
                "prefix_length": _coerce_int(mm_row.get("prefix_length")),
                "ani_to_nearest_index": mm_row.get("ani_to_nearest_index", cnn_row.get("ani_to_nearest_index", "")),
                "ani_bin": mm_row.get("ani_bin", cnn_row.get("ani_bin", "")),
                "label": label,
                "minimap2_mapped": _coerce_int(mm_row.get("mapped", 0)),
                "minimap2_mapq": _coerce_int(mm_row.get("mapq", 0)),
                "minimap2_decision": mm_decision,
                "cnn_probability": _coerce_float(cnn_row.get("probability")),
                "cnn_threshold": _coerce_float(cnn_row.get("threshold")),
                "cnn_decision": cnn_decision,
                "decision": 1 if mm_decision == 1 else cnn_decision,
                "rescued_by_cnn": rescued,
                "cnn_rescued_true_positive": int(rescued and label == 1),
                "cnn_rescued_false_positive": int(rescued and label == 0),
            }
        )
    return out


def _hybrid_summary_rows(
    results_dir: Path,
    ml_configs: list[dict[str, Any]],
    policy_suffix: str,
    hybrid_index_variants: list[str],
) -> list[dict[str, Any]]:
    speed_path = results_dir / f"hybrid_operational_speed{_policy_file_suffix(policy_suffix)}.csv"
    if not speed_path.exists():
        raise RuntimeError(f"Missing hybrid speed table: {speed_path}")
    speed_by_method = {(row["method"], row["dataset"]): row for row in _read_csv(speed_path)}
    out: list[dict[str, Any]] = []
    for ml_config in ml_configs:
        model_name = str(ml_config["model"]["name"])
        for index_variant in hybrid_index_variants:
            method = _hybrid_method_name(index_variant, model_name)
            rows = read_tsv(_hybrid_prediction_path(results_dir, "wastewater_mixture", method, policy_suffix))
            speed = speed_by_method.get((method, "wastewater_mixture"), {})
            for row in _metrics_by_prefix(rows, "wastewater_mixture"):
                out.append(
                    {
                        "method": method,
                        "prefix_length": row["prefix_length"],
                        "viral_recall": row["viral_recall"],
                        "false_viral_rejection_rate": row["false_viral_rejection_rate"],
                        "background_rejection": row["background_rejection"],
                        "viral_fraction_before": row["viral_fraction_before"],
                        "viral_fraction_after": row["viral_fraction_after"],
                        "enrichment_factor": row["enrichment_factor"],
                        "total_kept_fraction": row["total_kept_fraction"],
                        "reads_per_second": speed.get("reads_per_second", ""),
                        "estimated_ms_per_read": speed.get("estimated_ms_per_read", ""),
                    }
                )
    return out


def _hybrid_rescue_rows(
    method: str,
    index_variant: str,
    cnn_model: str,
    dataset: str,
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key, group in _group(rows, ["prefix_length"]).items():
        n = len(group)
        minimap2_positive = sum(_coerce_int(row.get("minimap2_decision", 0)) for row in group)
        minimap2_negative = n - minimap2_positive
        out.append(
            {
                "method": method,
                "index_variant": index_variant,
                "cnn_model": cnn_model,
                "dataset": dataset,
                "prefix_length": key[0],
                "n": n,
                "minimap2_positive": minimap2_positive,
                "minimap2_negative": minimap2_negative,
                "cnn_rescued_true_positive": sum(_coerce_int(row.get("cnn_rescued_true_positive", 0)) for row in group),
                "cnn_rescued_false_positive": sum(_coerce_int(row.get("cnn_rescued_false_positive", 0)) for row in group),
                "hybrid_total_positive": sum(_coerce_int(row.get("decision", 0)) for row in group),
                "cnn_rescue_fraction": f"{(minimap2_negative / n) if n else 0.0:.6f}",
            }
        )
    return sorted(out, key=lambda row: int(row["prefix_length"]))


def _hybrid_speed_row(
    config: dict[str, Any],
    ml_config: dict[str, Any],
    method: str,
    index_variant: str,
    cnn_model: str,
    dataset: str,
    rows: list[dict[str, Any]],
    policy_suffix: str,
) -> dict[str, Any]:
    minimap2_speed = _lookup_minimap2_speed(config, index_variant, dataset, policy_suffix)
    cnn_speed = _lookup_cnn_speed(ml_config, dataset)
    minimap2_seconds = _coerce_float(minimap2_speed.get("mapping_seconds"))
    cnn_seconds = _coerce_float(cnn_speed.get("total_seconds"))
    if minimap2_seconds <= 0 or cnn_seconds <= 0:
        raise RuntimeError(
            f"Missing speed fields for hybrid {method}/{dataset}: "
            f"minimap2_mapping_seconds={minimap2_speed.get('mapping_seconds', '')} "
            f"cnn_total_seconds={cnn_speed.get('total_seconds', '')}"
        )
    num_reads = _coerce_int(minimap2_speed.get("num_reads"), len(rows))
    num_bases = _coerce_int(minimap2_speed.get("num_bases"), _coerce_int(cnn_speed.get("num_bases"), 0))
    minimap2_negative = sum(1 for row in rows if _coerce_int(row.get("minimap2_decision", 0)) == 0)
    rescue_fraction = minimap2_negative / len(rows) if rows else 0.0
    hybrid_seconds = minimap2_seconds + cnn_seconds * rescue_fraction
    reads_per_second = num_reads / hybrid_seconds if hybrid_seconds else 0.0
    return {
        "method": method,
        "index_variant": index_variant,
        "cnn_model": cnn_model,
        "dataset": dataset,
        "num_reads": num_reads,
        "num_bases": num_bases,
        "minimap2_mapping_seconds": f"{minimap2_seconds:.6f}",
        "cnn_total_seconds": f"{cnn_seconds:.6f}",
        "minimap2_negative_fraction": f"{rescue_fraction:.6f}",
        "hybrid_total_seconds": f"{hybrid_seconds:.6f}",
        "reads_per_second": f"{reads_per_second:.3f}",
        "estimated_ms_per_read": f"{(1000.0 / reads_per_second) if reads_per_second else 0.0:.6f}",
    }


def _read_minimap2_hybrid_predictions(config: dict[str, Any], index_variant: str, dataset: str, policy_suffix: str) -> list[dict[str, str]]:
    path = Path(config["paths"]["results_dir"]) / "predictions" / f"{index_variant}_{dataset}_predictions{_policy_file_suffix(policy_suffix)}.tsv"
    if not path.exists():
        raise RuntimeError(f"Missing minimap2 predictions for hybrid: {path}. Run script 31 first.")
    return read_tsv(path)


def _read_cnn_hybrid_predictions(ml_config: dict[str, Any], dataset: str, policy_suffix: str) -> list[dict[str, str]]:
    model_name = str(ml_config["model"]["name"])
    path = Path(ml_config["outputs"]["root"]) / "predictions" / f"{dataset}_{model_name}_predictions{_policy_file_suffix(policy_suffix)}.tsv"
    if not path.exists():
        raise RuntimeError(f"Missing CNN predictions for hybrid: {path}. Run script 37 without --reuse-ml-predictions first.")
    return read_tsv(path)


def _lookup_minimap2_speed(config: dict[str, Any], index_variant: str, dataset: str, policy_suffix: str) -> dict[str, str]:
    path = Path(config["paths"]["results_dir"]) / f"minimap2_operational_speed{_policy_file_suffix(policy_suffix)}.csv"
    if not path.exists():
        raise RuntimeError(f"Missing minimap2 speed table for hybrid: {path}. Run script 31 first.")
    for row in _read_csv(path):
        if row.get("index_variant") == index_variant and row.get("dataset") == dataset:
            return row
    raise RuntimeError(f"No minimap2 speed row found for index_variant={index_variant} dataset={dataset} in {path}")


def _lookup_cnn_speed(ml_config: dict[str, Any], dataset: str) -> dict[str, str]:
    model_name = str(ml_config["model"]["name"])
    path = Path(ml_config["outputs"]["root"]) / "metrics" / f"{model_name}_speed.csv"
    if not path.exists():
        raise RuntimeError(f"Missing CNN speed table for hybrid: {path}. Run script 37 without --reuse-ml-predictions first.")
    for row in _read_csv(path):
        if row.get("dataset") == dataset:
            return row
    raise RuntimeError(f"No CNN speed row found for model={model_name} dataset={dataset} in {path}")


def _unique_rows_by_hybrid_key(rows: list[dict[str, str]], source: str) -> dict[tuple[str, str, int], dict[str, str]]:
    out: dict[tuple[str, str, int], dict[str, str]] = {}
    duplicates: list[tuple[str, str, int]] = []
    for row in rows:
        key = _hybrid_key(row)
        if key in out:
            duplicates.append(key)
        out[key] = row
    if duplicates:
        examples = ", ".join("|".join(map(str, key)) for key in duplicates[:5])
        raise RuntimeError(f"Duplicate {source} prediction keys for hybrid join: {examples}")
    return out


def _hybrid_key(row: dict[str, Any]) -> tuple[str, str, int]:
    return (str(row.get("dataset", "")), str(row.get("read_id", "")), _coerce_int(row.get("prefix_length", 0)))


def _hybrid_method_name(index_variant: str, cnn_model: str) -> str:
    return f"hybrid_{index_variant}_{cnn_model}"


def _hybrid_prediction_path(results_dir: Path, dataset: str, method: str, policy_suffix: str) -> Path:
    return results_dir / "predictions" / f"{dataset}_{method}_predictions{_policy_file_suffix(policy_suffix)}.tsv"


def _read_hybrid_plot_prediction_sets(
    results_dir: Path,
    ml_configs: list[dict[str, Any]],
    hybrid_index_variants: list[str],
    dataset: str,
    policy_suffix: str,
) -> list[list[dict[str, str]]]:
    out: list[list[dict[str, str]]] = []
    for ml_config in ml_configs:
        model_name = str(ml_config["model"]["name"])
        for index_variant in hybrid_index_variants:
            method = _hybrid_method_name(index_variant, model_name)
            path = _hybrid_prediction_path(results_dir, dataset, method, policy_suffix)
            if not path.exists():
                raise RuntimeError(f"Missing hybrid prediction file for plotting: {path}")
            out.append(read_tsv(path))
    return out


def _read_minimap2_policy_csv(config: dict[str, Any], basename: str, policy_suffix: str = "") -> list[dict[str, str]]:
    path = Path(config["paths"]["results_dir"]) / f"{basename}{_policy_file_suffix(policy_suffix)}.csv"
    if policy_suffix and not path.exists():
        raise RuntimeError(
            f"Missing matched minimap2 {policy_suffix} file: {path}. "
            "Rerun scripts 30, 31, and 32 for configs/minimap2_ani_benchmark.yaml."
        )
    return _read_csv(path)


def _plot_comparison(
    out_root: Path,
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    include_hybrid: bool = False,
    hybrid_index_variants: list[str] | None = None,
) -> dict[str, str]:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for plotting.") from exc
    fig_dir = ensure_dir(out_root / "figures")
    outputs = {
        "fig1": str(
            _plot_viral_recall_with_cnn(
                config,
                ml_configs,
                fig_dir / "fig1_viral_recall_by_ani_with_cnn.png",
                plt,
                hybrid_results_dir=out_root,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
            )
        ),
        "fig2": str(
            _plot_background_with_cnn(
                config,
                ml_configs,
                fig_dir / "fig2_background_rejection_with_cnn.png",
                plt,
                hybrid_results_dir=out_root,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
            )
        ),
        "fig3": str(_plot_summary_tradeoff(out_root / "adaptive_sampling_summary.csv", fig_dir / "fig3_wastewater_enrichment_with_cnn.png", plt)),
        "fig4": str(
            _plot_speed_with_cnn(
                config,
                ml_configs,
                fig_dir / "fig4_operational_speed_with_cnn.png",
                plt,
                hybrid_results_dir=out_root,
                include_hybrid=include_hybrid,
            )
        ),
    }
    for suffix, min_rejection in _comparison_threshold_policy_specs(ml_configs):
        label = _background_rejection_plot_label(min_rejection)
        outputs[f"fig1_{suffix}"] = str(
            _plot_viral_recall_with_cnn(
                config,
                ml_configs,
                fig_dir / f"fig1_viral_recall_by_ani_with_cnn_{suffix}.png",
                plt,
                policy_suffix=suffix,
                title_suffix=label,
                hybrid_results_dir=out_root,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
            )
        )
        outputs[f"fig2_{suffix}"] = str(
            _plot_background_with_cnn(
                config,
                ml_configs,
                fig_dir / f"fig2_background_rejection_with_cnn_{suffix}.png",
                plt,
                policy_suffix=suffix,
                title_suffix=label,
                hybrid_results_dir=out_root,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
            )
        )
        outputs[f"fig3_{suffix}"] = str(
            _plot_summary_tradeoff(
                out_root / f"adaptive_sampling_summary{_policy_file_suffix(suffix)}.csv",
                fig_dir / f"fig3_wastewater_enrichment_with_cnn_{suffix}.png",
                plt,
                title_suffix=label,
            )
        )
    return outputs


def _background_rejection_plot_label(min_rejection: float) -> str:
    return f"ML thresholds selected at >= {float(min_rejection):.0%} validation background rejection"


def _format_plot_value(value: float) -> str:
    abs_value = abs(value)
    if abs_value >= 1000:
        return f"{value:,.0f}"
    if abs_value >= 100:
        return f"{value:.0f}"
    if abs_value >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def _annotate_line_points(ax: Any, x_values: Iterable[Any], y_values: Iterable[float]) -> None:
    for x_value, y_value in zip(x_values, y_values):
        if math.isnan(y_value):
            continue
        ax.annotate(
            _format_plot_value(y_value),
            (x_value, y_value),
            textcoords="offset points",
            xytext=(0, 5),
            ha="center",
            va="bottom",
            fontsize=6,
        )


def _annotate_bars(ax: Any, x_values: Iterable[Any], heights: Iterable[float]) -> None:
    for x_value, height in zip(x_values, heights):
        if math.isnan(height):
            continue
        ax.annotate(
            _format_plot_value(height),
            (x_value, height),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            va="bottom",
            fontsize=6,
            rotation=90,
        )


def _pad_y_axis_for_value_labels(ax: Any, fraction: float = 0.14) -> None:
    bottom, top = ax.get_ylim()
    if top <= bottom:
        return
    ax.set_ylim(bottom, top + (top - bottom) * fraction)


def _plot_viral_recall_with_cnn(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    output: Path,
    plt: Any,
    policy_suffix: str = "",
    title_suffix: str = "",
    hybrid_results_dir: Path | None = None,
    include_hybrid: bool = False,
    hybrid_index_variants: list[str] | None = None,
) -> Path:
    rows = []
    for row in _read_minimap2_policy_csv(config, "viral_recall_by_ani", policy_suffix):
        rows.append({"method": row["index_variant"], **row})
    for ml_config in ml_configs:
        cnn_rows = read_tsv(Path(ml_config["outputs"]["root"]) / "predictions" / f"viral_test_{ml_config['model']['name']}_predictions{_policy_file_suffix(policy_suffix)}.tsv")
        for key, group in _group(cnn_rows, ["prefix_length", "ani_bin"]).items():
            recall = sum(int(row["decision"]) for row in group) / len(group)
            rows.append({"method": ml_config["model"]["name"], "prefix_length": key[0], "ani_bin": key[1], "viral_recall": f"{recall:.6f}"})
    if include_hybrid:
        if hybrid_results_dir is None:
            raise RuntimeError("hybrid_results_dir is required for hybrid plotting.")
        for hybrid_rows in _read_hybrid_plot_prediction_sets(hybrid_results_dir, ml_configs, hybrid_index_variants or ["minus_test"], "viral_test", policy_suffix):
            method = hybrid_rows[0]["method"] if hybrid_rows else ""
            for key, group in _group(hybrid_rows, ["prefix_length", "ani_bin"]).items():
                recall = sum(int(row["decision"]) for row in group) / len(group)
                rows.append({"method": method, "prefix_length": key[0], "ani_bin": key[1], "viral_recall": f"{recall:.6f}"})
    prefixes = sorted({int(row["prefix_length"]) for row in rows})
    fig, axes = plt.subplots(1, len(prefixes), figsize=(4.3 * len(prefixes), 4), sharey=True, squeeze=False)
    for ax, prefix in zip(axes[0], prefixes):
        part = [row for row in rows if int(row["prefix_length"]) == prefix]
        bins = sorted({row["ani_bin"] for row in part}, key=_bin_sort_key)
        for method in sorted({row["method"] for row in part}):
            by_bin = {row["ani_bin"]: row for row in part if row["method"] == method}
            values = [float(by_bin[b]["viral_recall"]) if b in by_bin else math.nan for b in bins]
            ax.plot(bins, values, marker="o", label=method)
            _annotate_line_points(ax, bins, values)
        ax.set_title(f"{prefix} bp")
        ax.set_xlabel("ANI bin")
        ax.set_ylim(-0.03, 1.12)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(True, alpha=0.25)
    axes[0][0].set_ylabel("viral recall")
    axes[0][-1].legend(fontsize=8)
    if title_suffix:
        fig.suptitle(title_suffix, fontsize=10)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def _plot_background_with_cnn(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    output: Path,
    plt: Any,
    policy_suffix: str = "",
    title_suffix: str = "",
    hybrid_results_dir: Path | None = None,
    include_hybrid: bool = False,
    hybrid_index_variants: list[str] | None = None,
) -> Path:
    rows = []
    for row in _read_minimap2_policy_csv(config, "background_rejection_by_group", policy_suffix):
        rows.append({"method": row["index_variant"], **row})
    for ml_config in ml_configs:
        cnn_rows = read_tsv(Path(ml_config["outputs"]["root"]) / "predictions" / f"negative_all_{ml_config['model']['name']}_predictions{_policy_file_suffix(policy_suffix)}.tsv")
        for key, group in _group(cnn_rows, ["prefix_length", "negative_group"]).items():
            rejection = sum(1 - int(row["decision"]) for row in group) / len(group)
            rows.append({"method": ml_config["model"]["name"], "prefix_length": key[0], "negative_group": key[1], "background_rejection": f"{rejection:.6f}"})
    if include_hybrid:
        if hybrid_results_dir is None:
            raise RuntimeError("hybrid_results_dir is required for hybrid plotting.")
        for hybrid_rows in _read_hybrid_plot_prediction_sets(hybrid_results_dir, ml_configs, hybrid_index_variants or ["minus_test"], "negative_all", policy_suffix):
            method = hybrid_rows[0]["method"] if hybrid_rows else ""
            for key, group in _group(hybrid_rows, ["prefix_length", "negative_group"]).items():
                rejection = sum(1 - int(row["decision"]) for row in group) / len(group)
                rows.append({"method": method, "prefix_length": key[0], "negative_group": key[1], "background_rejection": f"{rejection:.6f}"})
    prefixes = sorted({int(row["prefix_length"]) for row in rows})
    fig, axes = plt.subplots(1, len(prefixes), figsize=(4.3 * len(prefixes), 4), sharey=True, squeeze=False)
    for ax, prefix in zip(axes[0], prefixes):
        part = [row for row in rows if int(row["prefix_length"]) == prefix]
        groups = sorted({row["negative_group"] for row in part})
        methods = sorted({row["method"] for row in part})
        width = 0.8 / max(1, len(methods))
        for idx, method in enumerate(methods):
            by_group = {row["negative_group"]: row for row in part if row["method"] == method}
            x = [i + idx * width for i in range(len(groups))]
            heights = [float(by_group[g]["background_rejection"]) if g in by_group else 0.0 for g in groups]
            ax.bar(x, heights, width=width, label=method)
            _annotate_bars(ax, x, heights)
        ax.set_title(f"{prefix} bp")
        ax.set_xticks([i + width * (len(methods) - 1) / 2 for i in range(len(groups))])
        ax.set_xticklabels(groups, rotation=35, ha="right")
        ax.grid(True, axis="y", alpha=0.25)
        _pad_y_axis_for_value_labels(ax)
    axes[0][0].set_ylabel("background rejection")
    axes[0][-1].legend(fontsize=8)
    if title_suffix:
        fig.suptitle(title_suffix, fontsize=10)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def _plot_summary_tradeoff(summary_path: Path, output: Path, plt: Any, title_suffix: str = "") -> Path:
    rows = _read_csv(summary_path)
    prefixes = sorted({int(row["prefix_length"]) for row in rows})
    methods = sorted({row["method"] for row in rows})
    panels = [("enrichment_factor", "fold enrichment", 1.0), ("viral_recall", "viral recall", None), ("total_kept_fraction", "total kept fraction", None)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    width = 0.8 / max(1, len(methods))
    for ax, (metric, ylabel, baseline) in zip(axes, panels):
        for idx, method in enumerate(methods):
            by_prefix = {int(row["prefix_length"]): row for row in rows if row["method"] == method}
            x = [i + idx * width for i in range(len(prefixes))]
            heights = [float(by_prefix[p][metric]) if p in by_prefix else 0.0 for p in prefixes]
            ax.bar(x, heights, width=width, label=method)
            _annotate_bars(ax, x, heights)
        if baseline is not None:
            ax.axhline(baseline, color="0.25", linestyle="--", linewidth=0.9)
        ax.set_xticks([i + width * (len(methods) - 1) / 2 for i in range(len(prefixes))])
        ax.set_xticklabels([str(p) for p in prefixes])
        ax.set_xlabel("prefix length")
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.25)
        _pad_y_axis_for_value_labels(ax)
    axes[-1].legend(fontsize=8)
    if title_suffix:
        fig.suptitle(title_suffix, fontsize=10)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def _plot_speed_with_cnn(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    output: Path,
    plt: Any,
    hybrid_results_dir: Path | None = None,
    include_hybrid: bool = False,
) -> Path:
    rows = []
    for row in _read_csv(Path(config["paths"]["results_dir"]) / "minimap2_operational_speed.csv"):
        if row.get("dataset") == "wastewater_mixture":
            rows.append({"method": row["index_variant"], **row})
    for ml_config in ml_configs:
        for row in _read_csv(Path(ml_config["outputs"]["root"]) / "metrics" / f"{ml_config['model']['name']}_speed.csv"):
            if row.get("dataset") == "wastewater_mixture":
                rows.append({"method": row["model"], **row})
    if include_hybrid:
        if hybrid_results_dir is None:
            raise RuntimeError("hybrid_results_dir is required for hybrid speed plotting.")
        for row in _read_csv(hybrid_results_dir / "hybrid_operational_speed.csv"):
            if row.get("dataset") == "wastewater_mixture":
                rows.append({"method": row["method"], **row})
    methods = [row["method"] for row in rows]
    x = list(range(len(rows)))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    reads_per_second = [float(row["reads_per_second"]) for row in rows]
    axes[0].bar(x, reads_per_second)
    _annotate_bars(axes[0], x, reads_per_second)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(methods, rotation=20, ha="right")
    axes[0].set_ylabel("reads per second")
    axes[0].grid(True, axis="y", alpha=0.25)
    _pad_y_axis_for_value_labels(axes[0])
    estimated_ms_per_read = [float(row["estimated_ms_per_read"]) for row in rows]
    axes[1].bar(x, estimated_ms_per_read)
    _annotate_bars(axes[1], x, estimated_ms_per_read)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(methods, rotation=20, ha="right")
    axes[1].set_ylabel("estimated ms/read")
    axes[1].grid(True, axis="y", alpha=0.25)
    _pad_y_axis_for_value_labels(axes[1])
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def run_ani_cnn_sweep(
    sweep_config: dict[str, Any],
    sweep_config_path: str | Path,
    dry_run: bool = False,
    write_bash: str | None = None,
    finalize_only: bool = False,
    write_trial_bash_dir: str | None = None,
) -> dict[str, str]:
    out_dir = ensure_dir(sweep_config.get("output_dir", "outputs/ml_ani_benchmark/hparams"))
    base = load_config(sweep_config["base_config"])
    trials = _trial_configs(base, sweep_config)
    trial_outputs_root = Path(sweep_config.get("trial_outputs_root", Path(base["outputs"]["root"]) / "sweeps"))
    trial_manifest_root = sweep_config.get("trial_manifest_root")
    summary = []
    config_paths = []
    trial_script_mode = bool(write_trial_bash_dir)
    trial_config_dir = ensure_dir(Path(out_dir) / "trial_configs") if trial_script_mode else Path(out_dir)
    for index, config in enumerate(trials, start=1):
        trial_slug = f"trial_{index:03d}"
        trial_name = f"{config['model']['name']}_{trial_slug}"
        _apply_sweep_wandb_config(config, sweep_config, trial_name)
        config["outputs"]["root"] = str(trial_outputs_root / trial_name)
        if trial_manifest_root:
            manifest_dir = Path(str(trial_manifest_root)) / trial_slug
            config.setdefault("data", {})["manifest_dir"] = str(manifest_dir)
            config["data"]["index_cache_dir"] = str(manifest_dir / "fasta_indexes")
        path = trial_config_dir / (f"{trial_slug}.yaml" if trial_script_mode else f"{trial_name}.yaml")
        _write_yaml(path, config)
        config_paths.append(path)
        row = {"trial": index, "trial_name": trial_name, "config": str(path), "status": "written"}
        for key, value in config.get("sweep", {}).get("profiles", {}).items():
            row[f"profile_{key}"] = value
        if finalize_only:
            expected = _expected_training_outputs(config)
            row.update(expected)
            history = Path(expected["history"])
            if history.exists():
                row["status"] = "completed"
                row.update(_best_history_selection(history, sweep_config))
            else:
                row["status"] = "missing"
        elif not dry_run and not write_bash and not write_trial_bash_dir:
            command = [sys.executable, str(ROOT / "scripts/35_train_ani_cnn.py"), "--config", str(path)]
            completed = subprocess.run(command, cwd=str(ROOT), check=False)
            if completed.returncode != 0:
                raise RuntimeError(f"Trial failed with exit code {completed.returncode}: {' '.join(command)}")
            row.update(_expected_training_outputs(config))
            row["status"] = "completed"
            row.update(_best_history_selection(Path(row["history"]), sweep_config))
        summary.append(row)
    summary_path = Path(out_dir) / f"{base['model']['name']}_sweep_summary.tsv"
    write_tsv(summary_path, summary, sorted({key for row in summary for key in row}))
    outputs = {"sweep_summary": str(summary_path)}
    if write_bash:
        outputs["bash_script"] = str(_write_bash(Path(write_bash), Path(sweep_config_path), config_paths))
    if write_trial_bash_dir:
        outputs.update(_write_trial_bash_scripts(Path(write_trial_bash_dir), config_paths, sweep_config, Path(out_dir)))
    completed = [row for row in summary if row.get("status") == "completed"]
    if completed:
        best_row = _best_completed_row(completed, sweep_config)
        best_config = _write_best_config(completed, base, sweep_config, Path(out_dir))
        outputs["best_config"] = str(best_config)
        alias = _write_best_checkpoint_alias(best_row, base, sweep_config)
        if alias:
            outputs["best_checkpoint"] = alias
        outputs["best_full_train_script"] = str(_write_best_full_train_script(best_config, alias, sweep_config, Path(out_dir)))
    return outputs


def prepare_ani_cnn_long_horizon_finalists(
    sweep_config: dict[str, Any],
    sweep_config_path: str | Path,
    stage: str,
    top_k: int,
) -> dict[str, str]:
    stage = str(stage).strip().lower()
    if stage not in {"stage2", "stage3"}:
        raise RuntimeError("--stage must be one of: stage2, stage3")
    if int(top_k) < 1:
        raise RuntimeError("--top-k must be >= 1")

    base = load_config(sweep_config["base_config"])
    selection_config = _long_horizon_selection_config(sweep_config)
    root = Path(sweep_config.get("long_horizon_output_root", Path(sweep_config.get("output_dir", "outputs/ml_ani_benchmark/hparams")).parent))
    stage_dir = ensure_dir(root / stage)

    if stage == "stage2":
        candidates = _stage1_finalist_candidates(base, sweep_config, selection_config)
        selected = _select_long_horizon_candidates(candidates, int(top_k), selection_config)
        stage_rows = _write_long_horizon_stage(
            selected,
            stage=stage,
            stage_dir=stage_dir,
            sweep_config=sweep_config,
            training_overrides=_long_horizon_stage_training_overrides(stage),
        )
    else:
        stage2_candidates = _previous_stage_finalist_candidates(root / "stage2", selection_config)
        selected = _select_long_horizon_candidates(stage2_candidates, int(top_k), selection_config)
        selected.extend(_stage3_baseline_candidates(base, sweep_config, selection_config, selected))
        stage_rows = _write_long_horizon_stage(
            selected,
            stage=stage,
            stage_dir=stage_dir,
            sweep_config=sweep_config,
            training_overrides=_long_horizon_stage_training_overrides(stage),
        )

    summary_path = stage_dir / "finalist_summary.tsv"
    _write_public_tsv(summary_path, stage_rows)
    outputs: dict[str, str] = {
        "stage": stage,
        "summary": str(summary_path),
        "configs_dir": str(stage_dir / "configs"),
    }
    outputs.update(_write_long_horizon_stage_scripts(stage_dir, stage, [Path(row["config"]) for row in stage_rows], sweep_config))

    completed = [row for row in stage_rows if Path(str(row.get("history", ""))).exists()]
    if completed:
        outputs.update(_write_long_horizon_stage_best(completed, selection_config, stage_dir))
    else:
        outputs["best_config"] = ""
        outputs["best_checkpoint"] = ""

    return outputs


def _long_horizon_selection_config(sweep_config: dict[str, Any]) -> dict[str, Any]:
    config = dict(sweep_config)
    config["selection_metric"] = "val_br99_overall_score"
    configured_ties = [str(item) for item in sweep_config.get("long_horizon_selection_tie_breakers", [])]
    config["selection_tie_breakers"] = configured_ties or [
        "val_recall_at_br99_mean_equal",
        "val_recall_at_br99_min",
        "val_recall_at_br99_long_mean",
        "val_auprc",
    ]
    return config


def _long_horizon_stage_training_overrides(stage: str) -> dict[str, Any]:
    if stage == "stage2":
        return {
            "training.epochs": 500,
            "training.min_epochs": 160,
            "training.early_stopping_patience": 90,
            "training.monitor": "val_br99_overall_score",
            "training.monitor_mode": "max",
            "training.devices": 1,
            "training.strategy": "auto",
            "training.save_top_k": 1,
            "data.num_reads_per_epoch": 75000,
        }
    return {
        "training.epochs": 2000,
        "training.min_epochs": 800,
        "training.early_stopping_patience": 350,
        "training.monitor": "val_br99_overall_score",
        "training.monitor_mode": "max",
        "training.devices": 1,
        "training.strategy": "auto",
        "training.save_top_k": 1,
        "data.num_reads_per_epoch": 75000,
    }


def _stage1_finalist_candidates(
    base: dict[str, Any],
    sweep_config: dict[str, Any],
    selection_config: dict[str, Any],
) -> list[dict[str, Any]]:
    out_dir = Path(sweep_config.get("output_dir", "outputs/ml_ani_benchmark/hparams"))
    candidates: list[dict[str, Any]] = []
    for index, generated in enumerate(_trial_configs(base, sweep_config), start=1):
        trial_slug = f"trial_{index:03d}"
        trial_name = f"{generated['model']['name']}_{trial_slug}"
        _apply_sweep_wandb_config(generated, sweep_config, trial_name)
        generated["outputs"]["root"] = str(Path(base["outputs"]["root"]) / "sweeps" / trial_name)
        config_path = _stage1_trial_config_path(out_dir, trial_name, trial_slug)
        config = load_config(config_path) if config_path.exists() else generated
        row = _candidate_row(
            config,
            source_stage="stage1",
            source_name=trial_name,
            source_rank=index,
            source_config=config_path if config_path.exists() else "",
            selection_config=selection_config,
        )
        for key, value in config.get("sweep", {}).get("profiles", {}).items():
            row[f"profile_{key}"] = value
        candidates.append(row)
    return candidates


def _stage1_trial_config_path(out_dir: Path, trial_name: str, trial_slug: str) -> Path:
    paths = [
        out_dir / "trial_configs" / f"{trial_slug}.yaml",
        out_dir / f"{trial_name}.yaml",
    ]
    for path in paths:
        if path.exists():
            return path
    return paths[0]


def _previous_stage_finalist_candidates(stage_dir: Path, selection_config: dict[str, Any]) -> list[dict[str, Any]]:
    config_dir = stage_dir / "configs"
    if not config_dir.exists():
        raise RuntimeError(f"Missing previous-stage config directory: {config_dir}")
    candidates = []
    for index, path in enumerate(sorted(config_dir.glob("*.yaml")), start=1):
        config = load_config(path)
        candidates.append(
            _candidate_row(
                config,
                source_stage=stage_dir.name,
                source_name=path.stem,
                source_rank=index,
                source_config=path,
                selection_config=selection_config,
            )
        )
    return candidates


def _stage3_baseline_candidates(
    base: dict[str, Any],
    sweep_config: dict[str, Any],
    selection_config: dict[str, Any],
    already_selected: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    seen_sources = {str(row.get("source_name", "")) for row in already_selected}
    candidates: list[dict[str, Any]] = []
    for name, path in [
        ("nkax0ys1_like", Path("configs/train_ani_dna_protein_cnn_oe_checkv_fast.yaml")),
        ("trainweighted_200_1600", Path(sweep_config["base_config"])),
    ]:
        if name in seen_sources or not path.exists():
            continue
        config = load_config(path)
        candidates.append(
            _candidate_row(
                config,
                source_stage="baseline",
                source_name=name,
                source_rank=0,
                source_config=path,
                selection_config=selection_config,
            )
        )
        seen_sources.add(name)

    wider = [
        row
        for row in _stage1_finalist_candidates(base, sweep_config, selection_config)
        if row.get("profile_architecture") == "wider_long" and row.get("status") == "completed"
    ]
    if wider:
        best_wider = _select_long_horizon_candidates(wider, 1, selection_config)[0]
        if str(best_wider.get("source_name", "")) not in seen_sources:
            best_wider = dict(best_wider)
            best_wider["source_stage"] = "stage1_wider_long"
            candidates.append(best_wider)
    return candidates


def _candidate_row(
    config: dict[str, Any],
    source_stage: str,
    source_name: str,
    source_rank: int,
    source_config: str | Path,
    selection_config: dict[str, Any],
) -> dict[str, Any]:
    expected = _expected_training_outputs(config)
    row: dict[str, Any] = {
        "source_stage": source_stage,
        "source_name": source_name,
        "source_rank": source_rank,
        "source_config": str(source_config),
        "status": "missing",
        "model_size_proxy": _model_size_proxy(config),
        "_config": config,
        **expected,
    }
    history = Path(expected["history"])
    if history.exists():
        row["status"] = "completed"
        row.update(_best_history_selection(history, selection_config))
    return row


def _select_long_horizon_candidates(
    candidates: list[dict[str, Any]],
    top_k: int,
    selection_config: dict[str, Any],
) -> list[dict[str, Any]]:
    completed = [row for row in candidates if row.get("status") == "completed"]
    if len(completed) < int(top_k):
        raise RuntimeError(f"Only {len(completed)} completed candidates were found; need at least top_k={top_k}.")
    tie_breakers = [str(item) for item in selection_config.get("selection_tie_breakers", [])]

    def key(row: dict[str, Any]) -> tuple[float, ...]:
        values = [_coerce_float(row.get("selection_score", -math.inf), -math.inf)]
        values.extend(_coerce_float(row.get(f"selection_tie_{name}", -math.inf), -math.inf) for name in tie_breakers)
        values.append(-_coerce_float(row.get("model_size_proxy", math.inf), math.inf))
        return tuple(values)

    return sorted(completed, key=key, reverse=True)[: int(top_k)]


def _write_long_horizon_stage(
    selected: list[dict[str, Any]],
    stage: str,
    stage_dir: Path,
    sweep_config: dict[str, Any],
    training_overrides: dict[str, Any],
) -> list[dict[str, Any]]:
    config_dir = ensure_dir(stage_dir / "configs")
    rows: list[dict[str, Any]] = []
    for index, source in enumerate(selected, start=1):
        slug = f"{stage}_{index:03d}"
        config = deepcopy(source["_config"])
        _apply_overrides(config, training_overrides)
        config["outputs"]["root"] = str(stage_dir / "runs" / slug)
        config.setdefault("long_horizon", {})
        config["long_horizon"].update(
            {
                "stage": stage,
                "source_stage": source.get("source_stage", ""),
                "source_name": source.get("source_name", ""),
                "selection_metric": "val_br99_overall_score",
                "selection_score": source.get("selection_score", ""),
                "selection_epoch": source.get("selection_epoch", ""),
            }
        )
        _apply_long_horizon_wandb(config, sweep_config, stage, slug, str(source.get("source_name", "")))
        path = config_dir / f"{slug}.yaml"
        _write_yaml(path, config)
        expected = _expected_training_outputs(config)
        row = {
            **{key: value for key, value in source.items() if not key.startswith("_")},
            "finalist": index,
            "stage": stage,
            "config": str(path),
            "script": str(stage_dir / "scripts" / f"run_{slug}.sh"),
            "log": str(Path("logs/hparam_tuning") / f"checkv_fast_longhorizon_{stage}" / f"{slug}.log"),
            "status": "written",
            "model_size_proxy": _model_size_proxy(config),
            **expected,
        }
        if Path(expected["history"]).exists():
            row["status"] = "completed"
            row.update(_best_history_selection(Path(expected["history"]), _long_horizon_selection_config(sweep_config)))
        rows.append(row)
    return rows


def _apply_long_horizon_wandb(config: dict[str, Any], sweep_config: dict[str, Any], stage: str, slug: str, source_name: str) -> None:
    wandb = dict(config.get("wandb", {}))
    wandb.update(sweep_config.get("wandb", {}))
    wandb["group"] = f"checkv_fast_longhorizon_{stage}"
    seed = config.get("training", {}).get("seed", config.get("project", {}).get("seed", 42))
    wandb["name"] = f"{config['model']['name']}_{slug}_from_{source_name}_seed{seed}"
    tags = list(wandb.get("tags", []))
    for tag in ["long_horizon", stage, "br99_overall_score"]:
        if tag not in tags:
            tags.append(tag)
    wandb["tags"] = tags
    config["wandb"] = wandb


def _write_long_horizon_stage_scripts(
    stage_dir: Path,
    stage: str,
    config_paths: list[Path],
    sweep_config: dict[str, Any],
) -> dict[str, str]:
    script_dir = ensure_dir(stage_dir / "scripts")
    log_dir = Path("logs/hparam_tuning") / f"checkv_fast_longhorizon_{stage}"
    conda_env = str(sweep_config.get("conda_env", "genomic-transformer"))
    command_rows: list[dict[str, Any]] = []
    for index, config_path in enumerate(config_paths, start=1):
        slug = f"{stage}_{index:03d}"
        script_path = script_dir / f"run_{slug}.sh"
        log_path = log_dir / f"{slug}.log"
        nohup_log = log_dir / f"{slug}.nohup.log"
        lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "",
            f"cd {shlex.quote(str(ROOT))}",
            "",
            'source "$(conda info --base)/etc/profile.d/conda.sh"',
            f"conda activate {shlex.quote(conda_env)}",
            "",
            'export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"',
            'export WANDB_MODE="${WANDB_MODE:-online}"',
            "",
            f"mkdir -p {shlex.quote(str(log_dir))}",
            "",
            "python scripts/35_train_ani_cnn.py \\",
            f"  --config {shlex.quote(str(config_path))} \\",
            f"  2>&1 | tee {shlex.quote(str(log_path))}",
            "",
        ]
        with open(script_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines))
        os.chmod(script_path, 0o755)
        command_rows.append(
            {
                "finalist": index,
                "config": str(config_path),
                "script": str(script_path),
                "log": str(log_path),
                "command": f"CUDA_VISIBLE_DEVICES=0 bash {shlex.quote(str(script_path))}",
                "background_command": f"CUDA_VISIBLE_DEVICES=0 bash {shlex.quote(str(script_path))} > {shlex.quote(str(nohup_log))} 2>&1 &",
            }
        )
    commands_path = stage_dir / "commands.tsv"
    write_tsv(commands_path, command_rows, ["finalist", "config", "script", "log", "command", "background_command"])
    return {"scripts_dir": str(script_dir), "commands": str(commands_path)}


def _write_long_horizon_stage_best(
    completed: list[dict[str, Any]],
    selection_config: dict[str, Any],
    stage_dir: Path,
) -> dict[str, str]:
    best = _best_long_horizon_completed_row(completed, selection_config)
    best_config_path = stage_dir / "best_config.yaml"
    _write_yaml(best_config_path, load_config(best["config"]))
    checkpoint = Path(str(best.get("best_checkpoint", "")))
    alias_path = stage_dir / "models" / "best.ckpt"
    alias = ""
    if checkpoint.exists():
        ensure_dir(alias_path.parent)
        if alias_path.exists() or alias_path.is_symlink():
            alias_path.unlink()
        try:
            os.symlink(checkpoint.resolve(), alias_path)
        except OSError:
            shutil.copy2(checkpoint, alias_path)
        alias = str(alias_path)
    best_row_path = stage_dir / "best_selection.tsv"
    _write_public_tsv(best_row_path, [best])
    return {"best_config": str(best_config_path), "best_checkpoint": alias, "best_selection": str(best_row_path)}


def _best_long_horizon_completed_row(completed: list[dict[str, Any]], selection_config: dict[str, Any]) -> dict[str, Any]:
    ranked = _select_long_horizon_candidates(completed, len(completed), selection_config)
    best_score = _coerce_float(ranked[0].get("selection_score", -math.inf), -math.inf)
    near = [row for row in ranked if best_score - _coerce_float(row.get("selection_score", -math.inf), -math.inf) <= 0.01]
    return min(near, key=lambda row: _coerce_float(row.get("model_size_proxy", math.inf), math.inf))


def _model_size_proxy(config: dict[str, Any]) -> float:
    model = config.get("model", {})
    return float(
        int(model.get("channels", 0) or 0) * max(1, int(model.get("num_blocks", 1) or 1))
        + int(model.get("protein_channels", 0) or 0) * max(1, int(model.get("protein_num_blocks", 1) or 1))
        + int(model.get("fusion_hidden_dim", 0) or 0)
        + int(model.get("hidden_dim", 0) or 0)
        + int(model.get("embedding_dim", 0) or 0)
    )


def _write_public_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    public_rows = [{key: value for key, value in row.items() if not str(key).startswith("_")} for row in rows]
    fields = sorted({key for row in public_rows for key in row})
    write_tsv(path, public_rows, fields)


def _trial_configs(base: dict[str, Any], sweep_config: dict[str, Any]) -> list[dict[str, Any]]:
    grid = sweep_config.get("grid", {})
    keys = list(grid)
    trials = []
    profile_grid = sweep_config.get("profile_grid", {})
    profile_keys = list(profile_grid)
    profile_combos = itertools.product(*(profile_grid[key] for key in profile_keys)) if profile_keys else [()]
    grid_combos = list(itertools.product(*(grid[key] for key in keys))) if keys else [()]
    for profile_combo in profile_combos:
        profile_names: dict[str, str] = {}
        profile_overrides: dict[str, Any] = {}
        for group_name, profile in zip(profile_keys, profile_combo):
            profile_names[group_name] = str(profile.get("name", group_name))
            overrides = profile.get("overrides", {})
            if not isinstance(overrides, dict):
                overrides = {}
            profile_overrides.update(overrides)
        for combo in grid_combos:
            config = deepcopy(base)
            _apply_overrides(config, sweep_config.get("trial_overrides", {}))
            _apply_overrides(config, profile_overrides)
            for key, value in zip(keys, combo):
                _set_nested(config, key.split("."), value)
            if profile_names:
                config.setdefault("sweep", {})["profiles"] = profile_names
            trials.append(config)
    max_trials = sweep_config.get("max_trials")
    return trials[: int(max_trials)] if max_trials else trials


def _apply_sweep_wandb_config(config: dict[str, Any], sweep_config: dict[str, Any], trial_name: str) -> None:
    wandb = dict(config.get("wandb", {}))
    wandb.update(sweep_config.get("wandb", {}))
    wandb["name"] = f"{trial_name}_seed{config['training']['seed']}"
    config["wandb"] = wandb


def _write_best_config(completed: list[dict[str, Any]], base: dict[str, Any], sweep_config: dict[str, Any], out_dir: Path) -> Path:
    best = _best_completed_row(completed, sweep_config)
    config = load_config(best["config"])
    config["outputs"]["root"] = base["outputs"]["root"]
    config["wandb"]["name"] = f"{base['model']['name']}_best_seed{config['training']['seed']}"
    _apply_overrides(config, sweep_config.get("best_config_overrides", {}))
    path = out_dir / str(sweep_config.get("best_config_filename", f"{base['model']['name']}_best_config.yaml"))
    _write_yaml(path, config)
    return path


def _best_completed_row(completed: list[dict[str, Any]], sweep_config: dict[str, Any]) -> dict[str, Any]:
    tie_breakers = [str(item) for item in sweep_config.get("selection_tie_breakers", [])]

    def key(row: dict[str, Any]) -> tuple[float, ...]:
        values = [_coerce_float(row.get("selection_score", -math.inf))]
        for name in tie_breakers:
            values.append(_coerce_float(row.get(f"selection_tie_{name}", -math.inf)))
        return tuple(values)

    return max(completed, key=key)


def _write_best_checkpoint_alias(best_row: dict[str, Any], base: dict[str, Any], sweep_config: dict[str, Any]) -> str:
    source = Path(str(best_row.get("best_checkpoint", "")))
    if not source.exists():
        return ""
    alias_path = Path(sweep_config.get("best_checkpoint_path", Path(base["outputs"]["root"]) / "models" / "best.ckpt"))
    ensure_dir(alias_path.parent)
    if alias_path.exists() or alias_path.is_symlink():
        alias_path.unlink()
    try:
        os.symlink(source.resolve(), alias_path)
    except OSError:
        shutil.copy2(source, alias_path)
    return str(alias_path)


def _write_best_full_train_script(best_config: Path, init_checkpoint: str, sweep_config: dict[str, Any], out_dir: Path) -> Path:
    script_path = Path(sweep_config.get("best_full_train_script", out_dir / "run_best_full_train.sh"))
    ensure_dir(script_path.parent)
    log_dir = Path(sweep_config.get("trial_logs_dir", "logs/hparam_tuning"))
    conda_env = str(sweep_config.get("conda_env", "genomic-transformer"))
    log_path = log_dir / "best_full_train.log"
    init_lines = [
        'INIT_ARGS=()',
    ]
    if init_checkpoint:
        init_lines.extend(
            [
                'if [[ "${USE_SWEEP_INIT:-0}" == "1" ]]; then',
                f"  INIT_ARGS=(--init-checkpoint {shlex.quote(str(init_checkpoint))})",
                "fi",
            ]
        )
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f"cd {shlex.quote(str(ROOT))}",
        "",
        'source "$(conda info --base)/etc/profile.d/conda.sh"',
        f"conda activate {shlex.quote(conda_env)}",
        "",
        'export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"',
        'export WANDB_MODE="${WANDB_MODE:-online}"',
        "",
        f"mkdir -p {shlex.quote(str(log_dir))}",
        *init_lines,
        "",
        "python scripts/35_train_ani_cnn.py \\",
        f"  --config {shlex.quote(str(best_config))} \\",
        f'  "${{INIT_ARGS[@]}}" \\',
        f"  2>&1 | tee {shlex.quote(str(log_path))}",
        "",
    ]
    with open(script_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    os.chmod(script_path, 0o755)
    return script_path


def _write_trial_bash_scripts(
    script_dir: Path,
    config_paths: list[Path],
    sweep_config: dict[str, Any],
    out_dir: Path,
) -> dict[str, str]:
    script_dir = ensure_dir(script_dir)
    log_dir = Path(sweep_config.get("trial_logs_dir", "logs/hparam_tuning"))
    conda_env = str(sweep_config.get("conda_env", "genomic-transformer"))
    command_rows: list[dict[str, Any]] = []
    for index, config_path in enumerate(config_paths, start=1):
        trial_slug = f"trial_{index:03d}"
        script_path = script_dir / f"run_{trial_slug}.sh"
        log_path = log_dir / f"{trial_slug}.log"
        command = f"CUDA_VISIBLE_DEVICES=0 bash {shlex.quote(str(script_path))}"
        prepare_lines: list[str] = []
        if bool(sweep_config.get("prepare_before_train", False)):
            prepare_lines = [
                "python scripts/33_prepare_ani_cnn_data.py \\",
                f"  --config {shlex.quote(str(config_path))}",
                "",
            ]
        lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "",
            f"cd {shlex.quote(str(ROOT))}",
            "",
            'source "$(conda info --base)/etc/profile.d/conda.sh"',
            f"conda activate {shlex.quote(conda_env)}",
            "",
            'export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"',
            'export WANDB_MODE="${WANDB_MODE:-online}"',
            "",
            f"mkdir -p {shlex.quote(str(log_dir))}",
            "",
            *prepare_lines,
            "python scripts/35_train_ani_cnn.py \\",
            f"  --config {shlex.quote(str(config_path))} \\",
            f"  2>&1 | tee {shlex.quote(str(log_path))}",
            "",
        ]
        with open(script_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines))
        os.chmod(script_path, 0o755)
        command_rows.append(
            {
                "trial": index,
                "config": str(config_path),
                "script": str(script_path),
                "log": str(log_path),
                "command": command,
            }
        )
    commands_path = out_dir / "trial_commands.tsv"
    write_tsv(commands_path, command_rows, ["trial", "config", "script", "log", "command"])
    return {"trial_scripts_dir": str(script_dir), "trial_commands": str(commands_path)}


def _write_bash(path: Path, sweep_config_path: Path, config_paths: list[Path]) -> Path:
    ensure_dir(path.parent)
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"cd {shlex.quote(str(ROOT))}",
        "# Activate before running:",
        "#   conda activate genomic-transformer",
        "export WANDB_MODE=\"${WANDB_MODE:-offline}\"",
        "",
    ]
    for index, config_path in enumerate(config_paths, start=1):
        lines.append(f"echo '[ani-cnn-sweep] trial {index}/{len(config_paths)}: {config_path}'")
        lines.append(f"python scripts/35_train_ani_cnn.py --config {shlex.quote(str(config_path))}")
        lines.append("")
    lines.append("echo '[ani-cnn-sweep] finalizing best config'")
    lines.append(f"python scripts/34_sweep_ani_cnn_hparams.py --config {shlex.quote(str(sweep_config_path))} --finalize-only")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    os.chmod(path, 0o755)
    return path


def _expected_training_outputs(config: dict[str, Any]) -> dict[str, str]:
    root = Path(config["outputs"]["root"])
    model_name = config["model"]["name"]
    seed = int(config["training"]["seed"])
    return {
        "best_checkpoint": str(root / "models" / f"{model_name}_seed{seed}_best.ckpt"),
        "final_checkpoint": str(root / "models" / f"{model_name}_seed{seed}_final.ckpt"),
        "history": str(root / "metrics" / f"{model_name}_seed{seed}_val_by_epoch.tsv"),
    }


def _best_history_selection(path: Path, sweep_config: dict[str, Any]) -> dict[str, Any]:
    rows = read_tsv(path)
    if not rows:
        return {"selection_score": float("nan")}
    metric = str(sweep_config.get("selection_metric", "val_adaptive_score"))
    tie_breakers = [str(item) for item in sweep_config.get("selection_tie_breakers", [])]
    best = max(rows, key=lambda row: tuple(_history_metric_value(row, name, sweep_config) for name in [metric, *tie_breakers]))
    out: dict[str, Any] = {
        "selection_metric": metric,
        "selection_score": _history_metric_value(best, metric, sweep_config),
        "selection_epoch": best.get("epoch", ""),
    }
    for name in tie_breakers:
        out[f"selection_tie_{name}"] = _history_metric_value(best, name, sweep_config)
    return out


def _history_metric_value(row: dict[str, Any], metric: str, sweep_config: dict[str, Any]) -> float:
    if metric in row and row.get(metric, "") != "":
        try:
            return float(row[metric])
        except (TypeError, ValueError):
            return -math.inf
    if metric in {"val_recall_at_br99_mean_equal", "val_recall_at_br99_min", "val_recall_at_br99_long_mean", "val_br99_overall_score", "val_br99_recall_mean", "val_br99_min_prefix_recall", "val_br99_minimap2_margin_mean", "val_br99_paper_score"} or metric.startswith("val_br99_recall_") or metric.startswith("val_br99_background_rejection_") or metric.startswith("val_br99_minimap2_margin_"):
        prefixes = [int(prefix) for prefix in sweep_config.get("selection_prefixes", [400, 800, 1200, 1600])]
        min_rejection = float(sweep_config.get("selection_min_background_rejection", 0.99))
        recalls = [
            _history_strict_recall_for_prefix(row, prefix, min_rejection)
            for prefix in prefixes
        ]
        if metric.startswith("val_br99_recall_") and metric != "val_br99_recall_mean":
            try:
                return _history_strict_recall_for_prefix(row, int(metric.rsplit("_", 1)[-1]), min_rejection)
            except ValueError:
                return -math.inf
        if metric.startswith("val_br99_background_rejection_"):
            try:
                return float(row.get(f"val_background_rejection_{int(metric.rsplit('_', 1)[-1])}", 0.0) or 0.0)
            except (TypeError, ValueError):
                return -math.inf
        if metric.startswith("val_br99_minimap2_margin_") and metric != "val_br99_minimap2_margin_mean":
            try:
                prefix = int(metric.rsplit("_", 1)[-1])
            except ValueError:
                return -math.inf
            baseline = _history_minimap2_recall_baseline(sweep_config, prefix)
            return _history_strict_recall_for_prefix(row, prefix, min_rejection) - baseline
        mean_recall = sum(recalls) / len(recalls) if recalls else 0.0
        min_recall = min(recalls) if recalls else 0.0
        if metric in {"val_recall_at_br99_min", "val_br99_min_prefix_recall"}:
            return min_recall
        if metric == "val_br99_recall_mean":
            return mean_recall
        long_prefixes = [int(prefix) for prefix in sweep_config.get("selection_long_prefixes", [1200, 1600])]
        long_recalls = [
            _history_strict_recall_for_prefix(row, prefix, min_rejection)
            for prefix in long_prefixes
        ]
        long_mean = sum(long_recalls) / len(long_recalls) if long_recalls else 0.0
        if metric == "val_recall_at_br99_long_mean":
            return long_mean
        if metric == "val_br99_overall_score":
            return _br99_overall_score(mean_recall, min_recall, long_mean)
        margins = [
            _history_strict_recall_for_prefix(row, prefix, min_rejection) - _history_minimap2_recall_baseline(sweep_config, prefix)
            for prefix in prefixes
        ]
        margin_mean = sum(margins) / len(margins) if margins else 0.0
        if metric == "val_br99_minimap2_margin_mean":
            return margin_mean
        if metric == "val_br99_paper_score":
            return _br99_paper_score(mean_recall, min_recall, margin_mean)
        return mean_recall
    return -math.inf


def _history_minimap2_recall_baseline(sweep_config: dict[str, Any], prefix: int) -> float:
    cfg = sweep_config.get("minimap2_recall_baseline", {})
    if not cfg:
        cfg = sweep_config.get("evaluation", {}).get("minimap2_recall_baseline", {})
    if not isinstance(cfg, dict):
        return 0.0
    try:
        return float(cfg.get(prefix, cfg.get(str(prefix), 0.0)) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _history_strict_recall_for_prefix(row: dict[str, Any], prefix: int, min_rejection: float) -> float:
    try:
        recall = float(row.get(f"val_viral_recall_{prefix}", 0.0) or 0.0)
        rejection = float(row.get(f"val_background_rejection_{prefix}", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return recall if rejection >= min_rejection else 0.0


def _best_score(path: Path, metric: str) -> float:
    rows = read_tsv(path)
    if not rows:
        return float("nan")
    return max(float(row.get(metric, "nan")) for row in rows)


def _apply_overrides(config: dict[str, Any], overrides: dict[str, Any]) -> None:
    for key, value in overrides.items():
        _set_nested(config, key.split("."), value)


def _set_nested(config: dict[str, Any], path: list[str], value: Any) -> None:
    node = config
    for part in path[:-1]:
        node = node.setdefault(part, {})
    node[path[-1]] = value


def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    try:
        import yaml
    except ImportError:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(_simple_yaml(data))
        return
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def _simple_yaml(value: Any, indent: int = 0) -> str:
    spaces = " " * indent
    if isinstance(value, dict):
        lines = []
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                lines.append(f"{spaces}{key}:")
                lines.append(_simple_yaml(item, indent + 2).rstrip("\n"))
            else:
                lines.append(f"{spaces}{key}: {_format_yaml_scalar(item)}")
        return "\n".join(lines) + "\n"
    if isinstance(value, list):
        if all(not isinstance(item, (dict, list)) for item in value):
            return f"{spaces}[{', '.join(_format_yaml_scalar(item) for item in value)}]\n"
        lines = []
        for item in value:
            if isinstance(item, (dict, list)):
                lines.append(f"{spaces}-")
                lines.append(_simple_yaml(item, indent + 2).rstrip("\n"))
            else:
                lines.append(f"{spaces}- {_format_yaml_scalar(item)}")
        return "\n".join(lines) + "\n"
    return f"{spaces}{_format_yaml_scalar(value)}\n"


def _format_yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if not text or any(char in text for char in [":", "#", "{", "}", "[", "]", ","]):
        return repr(text)
    return text


def analyze_ani_prediction_rows(rows: list[dict[str, Any]], top_n: int = 50) -> dict[str, list[dict[str, Any]]]:
    viral_rows = [row for row in rows if _prediction_label(row) == 1]
    background_rows = [row for row in rows if _prediction_label(row) == 0]
    viral_summary = []
    for key, part in _group(viral_rows, ["dataset", "prefix_length", "source_accession", "species", "family", "ani_bin"]).items():
        kept = sum(_prediction_decision(row) for row in part)
        viral_summary.append(
            {
                "dataset": key[0],
                "prefix_length": key[1],
                "source_accession": key[2],
                "species": key[3],
                "family": key[4],
                "ani_bin": key[5],
                "n": len(part),
                "viral_kept": kept,
                "viral_recall": _safe_ratio(kept, len(part)),
                **_probability_summary(part),
            }
        )
    background_summary = []
    normalized_background = [
        {**row, "negative_group": row.get("negative_group") or row.get("source_class") or "background"}
        for row in background_rows
    ]
    for key, part in _group(normalized_background, ["dataset", "prefix_length", "negative_group"]).items():
        false_positive = sum(_prediction_decision(row) for row in part)
        rejected = len(part) - false_positive
        background_summary.append(
            {
                "dataset": key[0],
                "prefix_length": key[1],
                "negative_group": key[2],
                "n": len(part),
                "background_rejected": rejected,
                "false_positive": false_positive,
                "background_rejection": _safe_ratio(rejected, len(part)),
                "false_positive_rate": _safe_ratio(false_positive, len(part)),
                **_probability_summary(part),
            }
        )
    viral_200 = [row for row in viral_rows if _prediction_prefix(row) == 200]
    background_fp_200 = [
        row
        for row in normalized_background
        if _prediction_prefix(row) == 200 and _prediction_decision(row)
    ]
    return {
        "viral_recall_by_accession": sorted(viral_summary, key=_diagnostic_group_sort_key),
        "background_rejection_by_group": sorted(background_summary, key=_diagnostic_group_sort_key),
        "lowest_viral_200bp": _rank_prediction_rows(sorted(viral_200, key=_prediction_probability), top_n),
        "highest_background_fp_200bp": _rank_prediction_rows(
            sorted(background_fp_200, key=_prediction_probability, reverse=True),
            top_n,
        ),
    }


def write_ani_prediction_diagnostics(prediction_paths: Iterable[str | Path], output_dir: str | Path, top_n: int = 50) -> dict[str, str]:
    rows: list[dict[str, Any]] = []
    for path in prediction_paths:
        rows.extend(read_tsv(path))
    summaries = analyze_ani_prediction_rows(rows, top_n=top_n)
    output = Path(output_dir)
    outputs = {
        "viral_recall_by_accession": output / "viral_recall_by_accession.csv",
        "background_rejection_by_group": output / "background_rejection_by_group.csv",
        "lowest_viral_200bp": output / "lowest_viral_200bp.csv",
        "highest_background_fp_200bp": output / "highest_background_fp_200bp.csv",
    }
    _write_csv(outputs["viral_recall_by_accession"], summaries["viral_recall_by_accession"], DIAGNOSTIC_VIRAL_FIELDS)
    _write_csv(outputs["background_rejection_by_group"], summaries["background_rejection_by_group"], DIAGNOSTIC_BACKGROUND_FIELDS)
    _write_csv(outputs["lowest_viral_200bp"], summaries["lowest_viral_200bp"], DIAGNOSTIC_TOP_FIELDS)
    _write_csv(outputs["highest_background_fp_200bp"], summaries["highest_background_fp_200bp"], DIAGNOSTIC_TOP_FIELDS)
    return {name: str(path) for name, path in outputs.items()}


def _prediction_label(row: dict[str, Any]) -> int:
    return _coerce_int(row.get("label", 0))


def _prediction_prefix(row: dict[str, Any]) -> int:
    return _coerce_int(row.get("prefix_length", 0))


def _prediction_probability(row: dict[str, Any]) -> float:
    return _coerce_float(row.get("probability", 0.0))


def _prediction_decision(row: dict[str, Any]) -> int:
    if row.get("decision", "") != "":
        return _coerce_int(row.get("decision", 0))
    return int(_prediction_probability(row) >= _coerce_float(row.get("threshold", 0.5)))


def _probability_summary(rows: list[dict[str, Any]]) -> dict[str, float | str]:
    if not rows:
        return {"probability_mean": "", "probability_median": "", "probability_min": "", "probability_max": ""}
    values = sorted(_prediction_probability(row) for row in rows)
    middle = len(values) // 2
    median = values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2
    return {
        "probability_mean": sum(values) / len(values),
        "probability_median": median,
        "probability_min": values[0],
        "probability_max": values[-1],
    }


def _rank_prediction_rows(rows: list[dict[str, Any]], top_n: int) -> list[dict[str, Any]]:
    out = []
    for rank, row in enumerate(rows[: max(0, int(top_n))], start=1):
        out.append({"rank": rank, **{field: row.get(field, "") for field in PREDICTION_FIELDS}})
    return out


def _diagnostic_group_sort_key(row: dict[str, Any]) -> tuple[str, int, str, str, str, str]:
    return (
        str(row.get("dataset", "")),
        _coerce_int(row.get("prefix_length", 0)),
        str(row.get("source_accession", "")),
        str(row.get("negative_group", "")),
        str(row.get("family", "")),
        str(row.get("ani_bin", "")),
    )


def _safe_ratio(num: int | float, den: int | float) -> float:
    return float(num) / float(den) if den else 0.0


def _coerce_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: str | Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def _unique_by_accession(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        out.setdefault(row.get("accession", ""), row)
    return [out[key] for key in sorted(out)]


def _group(rows: Iterable[dict[str, Any]], keys: list[str]) -> dict[tuple[str, ...], list[dict[str, Any]]]:
    out: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(str(row.get(item, "")) for item in keys)
        out.setdefault(key, []).append(row)
    return out


def _bin_sort_key(label: str) -> float:
    if not label:
        return 999.0
    if label == "out_of_range":
        return 60.0
    if "-" in label:
        try:
            return float(label.split("-", 1)[0])
        except ValueError:
            return 999.0
    return 999.0
