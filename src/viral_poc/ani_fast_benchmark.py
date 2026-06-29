from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import subprocess
import tempfile
import time
import uuid
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable

from .adaptive_latency import (
    LATENCY_BENCHMARK_FIELDS,
    _best_validation_recall_mean,
    _float as _latency_float,
    _microbenchmark_model,
    _plot_latency_outputs,
    _write_csv as _write_latency_csv,
)
from .ani_benchmark import (
    ANI_BENCHMARK_PREDICTION_COLUMNS,
    _adaptive_sampling_poc_summary,
    _as_characterization_config,
    _badread_reference_records_for_row,
    _binary_metrics,
    _bin_sort_key,
    _config_with_minimap2_background_rejection,
    _deterministic_rows,
    _final_paf_path,
    _group,
    _iter_fastq_sequences,
    _mapping_speed_row,
    _minimap2_threshold_policy_specs,
    _negative_group,
    _output_key_suffix,
    _policy_file_suffix,
    _prediction_rows,
    _read_csv,
    _read_optional_csv,
    _select_minimap2_params,
    _selected_fields,
    _selected_params_path,
    _viral_recall_by_ani,
    _background_rejection_by_group,
    _wastewater_enrichment,
    _write_csv,
    _write_index_fastas,
    _write_truth_fasta,
    _virus_fields,
    _plot_ani_benchmark,
)
from .characterization import is_phage_row, require_tools, tool_env
from .fasta import iter_fasta, load_or_build_fasta_index, normalize_accession, write_fasta
from .minimap2 import build_index, parse_paf_best, run_mapping
from .ml_features import tensorize_batch
from .ml_ani_benchmark import (
    HYBRID_PREDICTION_FIELDS,
    PREDICTION_FIELDS,
    POSITIVE_CLASS,
    AniBinaryLightningModule,
    _annotate_bars,
    _annotate_line_points,
    _config_with_background_rejection,
    _default_checkpoint_path,
    _format_plot_value,
    _metrics_by_prefix,
    _pad_y_axis_for_value_labels,
    _policy_file_suffix as _ml_policy_file_suffix,
    _threshold_policy_specs,
    eval_ani_cnn,
    predict_ani_dataset,
    select_adaptive_thresholds,
)
from .ml_models import require_torch
from .utils import ensure_dir, get_git_commit, load_config, open_text, read_tsv, write_tsv


FAST_TRUTH_COLUMNS = [
    "read_id",
    "parent_read_id",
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
    "sequence",
]

FAST_SPLIT_FIELDS = [
    "accession",
    "kingdom_class",
    "source_class",
    "species",
    "genus",
    "family",
    "phylum",
    "source",
    "selection_reason",
    "fasta_path",
    "sequence_id",
    "split",
    "ml_split",
]

FAST_COMPARISON_DATASETS = ["viral_test_fast", "negative_test_fast", "wastewater_mixture_fast"]
FAST_LEGACY_DATASET_MAP = {
    "viral_validation_fast": "viral_validation",
    "viral_test_fast": "viral_test",
    "negative_validation_fast": "negative_all",
    "negative_test_fast": "negative_all",
    "wastewater_mixture_fast": "wastewater_mixture",
}

FAST_HYBRID_RESCUE_FIELDS = [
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

FAST_HYBRID_SPEED_FIELDS = [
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
    "speed_source",
]

CUSTOM_FASTA_EVAL_FIELDS = [
    "read_id",
    "dataset",
    "parent_read_id",
    "source_accession",
    "source_class",
    "negative_group",
    "species",
    "genus",
    "family",
    "label",
    "prefix_length",
    "bin_length",
    "effective_prefix_length",
    "read_length",
    "ani_to_nearest_index",
    "ani_bin",
    "sequence",
]

CUSTOM_FASTA_MINIMAP2_FIELDS = [
    *ANI_BENCHMARK_PREDICTION_COLUMNS,
    "parent_read_id",
    "bin_length",
    "effective_prefix_length",
    "read_length",
]

CUSTOM_FASTA_CNN_FIELDS = [
    *PREDICTION_FIELDS,
    "parent_read_id",
    "bin_length",
    "effective_prefix_length",
    "read_length",
]

CUSTOM_FASTA_HYBRID_FIELDS = [
    *HYBRID_PREDICTION_FIELDS,
    "parent_read_id",
    "bin_length",
    "effective_prefix_length",
    "read_length",
]

CUSTOM_FASTA_SUMMARY_FIELDS = [
    "method",
    "bin_length",
    "input_reads_total",
    "eligible_reads",
    "viral_calls",
    "viral_fraction_eligible",
    "viral_fraction_all_reads",
    "minimap2_positive",
    "cnn_rescued_positive",
]

FAST_PAPER_PREFIX_LENGTHS = [200, 400, 800]
FAST_PAPER_METHOD_ORDER = ["ReadBouncer", "minimap2", "CNN", "ViroCatch"]

PLANT_VIRUS_TERMS = {
    "plant",
    "viridiplantae",
    "arabidopsis",
    "brassica",
    "capsicum",
    "citrus",
    "cucumis",
    "glycine",
    "maize",
    "nicotiana",
    "oryza",
    "pepper",
    "potato",
    "rice",
    "solanum",
    "tobacco",
    "tomato",
    "zea mays",
}


def load_ani_fast_config(path: str | Path) -> dict[str, Any]:
    config = load_config(path)
    config["_config_path"] = str(path)
    return config


def minimap2_fast_presets(config: dict[str, Any]) -> list[str]:
    minimap_cfg = config.get("minimap2", {})
    configured = minimap_cfg.get("presets")
    if configured:
        if isinstance(configured, str):
            return [item.strip() for item in configured.split(",") if item.strip()]
        return [str(item) for item in configured]
    return [str(minimap_cfg.get("preset", "map-ont"))]


def minimap2_fast_method_label(config: dict[str, Any], preset: str, index_variant: str) -> str:
    if _include_preset_in_minimap2_label(config):
        return f"{_preset_label(preset)}_{index_variant}"
    return index_variant


def minimap2_fast_index_specs(config: dict[str, Any], validation: bool) -> list[dict[str, str]]:
    fasta_names = {
        "all_human": "viral_human_all.fa",
        "minus_test": "viral_human_minus_test_val.fa" if validation else "viral_human_minus_test.fa",
        "train_matched": "viral_human_train_matched.fa",
    }
    configured_variants = config.get("minimap2", {}).get("index_variants")
    if configured_variants:
        if isinstance(configured_variants, str):
            index_variants = [item.strip() for item in configured_variants.split(",") if item.strip()]
        else:
            index_variants = [str(item) for item in configured_variants]
    else:
        index_variants = ["all_human", "minus_test"]
    unknown = sorted(set(index_variants) - set(fasta_names))
    if unknown:
        raise RuntimeError(f"Unknown minimap2 index_variants: {', '.join(unknown)}")
    specs: list[dict[str, str]] = []
    for preset in minimap2_fast_presets(config):
        for index_variant in index_variants:
            specs.append(
                {
                    "preset": preset,
                    "base_index_variant": index_variant,
                    "index_variant": minimap2_fast_method_label(config, preset, index_variant),
                    "fasta_name": fasta_names[index_variant],
                }
            )
    return specs


def _include_preset_in_minimap2_label(config: dict[str, Any]) -> bool:
    minimap_cfg = config.get("minimap2", {})
    if bool(minimap_cfg.get("include_preset_in_label", False)):
        return True
    configured = minimap_cfg.get("presets")
    if configured is None:
        return False
    return len(minimap2_fast_presets(config)) > 1


def _preset_label(preset: str) -> str:
    out = []
    for char in str(preset).lower():
        out.append(char if char.isalnum() else "_")
    label = "".join(out).strip("_")
    while "__" in label:
        label = label.replace("__", "_")
    return label or "preset"


def prepare_ani_fast_benchmark(config: dict[str, Any]) -> dict[str, str]:
    metadata_dir = ensure_dir(config["paths"]["metadata_dir"])
    ensure_dir(config["paths"]["reads_dir"])
    ensure_dir(config["paths"]["index_fasta_dir"])
    ensure_dir(config["paths"]["index_dir"])
    ensure_dir(config["paths"]["cache_dir"])
    ensure_dir(config["paths"]["results_dir"])

    source_metadata_dir = Path(config["paths"].get("source_metadata_dir", "data/minimap2_ani_benchmark/metadata"))
    human_src = Path(config["paths"].get("source_human_viruses_csv", source_metadata_dir / "human_infecting_viruses.csv"))
    selected_src = Path(config["paths"].get("source_selected_genomes_csv", source_metadata_dir / "human_virus_ani_selected_genomes.csv"))
    if not human_src.exists():
        raise RuntimeError(f"Missing existing ANI human-virus metadata: {human_src}. Run script 28 first.")
    if not selected_src.exists():
        raise RuntimeError(f"Missing existing ANI selected-genome metadata: {selected_src}. Run script 28 first.")

    human_rows = [_portable_viral_row(config, row) for row in _read_csv(human_src)]
    selected_rows = [_portable_viral_row(config, row) for row in _read_csv(selected_src)]

    human_path = _metadata_output_path(config, "human_viruses_csv", "human_infecting_viruses_fast.csv")
    selected_path = _metadata_output_path(config, "selected_genomes_csv", "human_virus_ani_selected_genomes_fast.csv")
    _write_csv(human_path, human_rows, _virus_fields())
    _write_csv(selected_path, selected_rows, _selected_fields())

    _write_index_fastas(config, human_rows, selected_rows)
    negative_rows = build_fast_negative_split_rows(config, human_rows)
    split_path = _metadata_output_path(config, "split_assignments", "fast_split_assignments.tsv")
    negative_path = _metadata_output_path(config, "negative_genomes", "fast_negative_genomes.tsv")
    write_tsv(split_path, negative_rows, FAST_SPLIT_FIELDS)
    write_tsv(negative_path, [row for row in negative_rows if row.get("ml_split") in {"val", "test"}], FAST_SPLIT_FIELDS)

    outputs = {
        "human_viruses": str(human_path),
        "selected_genomes": str(selected_path),
        "split_assignments": str(split_path),
        "negative_genomes": str(negative_path),
    }
    outputs.update({key: str(value) for key, value in write_fast_dataset_stats(config).items()})
    return outputs


def generate_ani_fast_reads(config: dict[str, Any], workers: int | None = None) -> dict[str, str]:
    require_tools(config, ["badread"])
    if workers is not None:
        config.setdefault("badread", {})["workers"] = int(workers)
    reads_dir = ensure_dir(config["paths"]["reads_dir"])
    selected_path = _metadata_output_path(config, "selected_genomes_csv", "human_virus_ani_selected_genomes_fast.csv")
    selected = _read_csv(selected_path)
    if not selected:
        raise RuntimeError(f"No FAST selected viral genomes found: {selected_path}. Run script 39 first.")

    outputs: dict[str, str] = {}
    for role in ["validation", "test"]:
        rows = [row for row in selected if row.get("role") == role]
        dataset = f"viral_{role}_fast"
        truth_path, fasta_path = _generate_fast_truth_and_prefixes(config, rows, dataset, reads_dir, viral=True)
        outputs[f"{dataset}_truth"] = str(truth_path)
        outputs[f"{dataset}_fasta"] = str(fasta_path)

    split_path = _metadata_output_path(config, "split_assignments", "fast_split_assignments.tsv")
    negative_rows = read_tsv(split_path)
    for split_name, dataset in [("val", "negative_validation_fast"), ("test", "negative_test_fast")]:
        rows = [row for row in negative_rows if row.get("ml_split") == split_name]
        truth_path, fasta_path = _generate_fast_truth_and_prefixes(config, rows, dataset, reads_dir, viral=False)
        outputs[f"{dataset}_truth"] = str(truth_path)
        outputs[f"{dataset}_fasta"] = str(fasta_path)

    mix_truth, mix_fasta = _write_fast_wastewater_mixture(config)
    outputs["wastewater_mixture_fast_truth"] = str(mix_truth)
    outputs["wastewater_mixture_fast_fasta"] = str(mix_fasta)
    outputs.update({key: str(value) for key, value in write_fast_dataset_stats(config).items()})
    return outputs


def tune_minimap2_ani_fast(config: dict[str, Any]) -> dict[str, str]:
    require_tools(config, ["minimap2"])
    results_dir = ensure_dir(Path(config["paths"]["results_dir"]))
    tuning_dir = ensure_dir(results_dir / "tuning")
    query_truth = _load_fast_tuning_truth(config)
    query_fasta = tuning_dir / "validation_fast_tuning_queries.fasta"
    _write_truth_fasta(query_fasta, query_truth)

    rows: list[dict[str, Any]] = []
    index_specs = minimap2_fast_index_specs(config, validation=True)
    total_variants = len(index_specs) * len(config["minimap2"]["k_values"]) * len(config["minimap2"]["w_values"])
    variant_idx = 0
    for spec in index_specs:
        source_fasta = Path(config["paths"]["index_fasta_dir"]) / spec["fasta_name"]
        for k in config["minimap2"]["k_values"]:
            for w in config["minimap2"]["w_values"]:
                variant_idx += 1
                print(
                    f"[ani-fast tuning {variant_idx}/{total_variants}] "
                    f"preset={spec['preset']} index={spec['base_index_variant']} method={spec['index_variant']} k={k} w={w}",
                    flush=True,
                )
                index_path = Path(config["paths"]["index_dir"]) / "tuning" / f"{spec['index_variant']}_k{k}_w{w}.mmi"
                if not index_path.exists():
                    build_index(config["tools"].get("minimap2", "minimap2"), source_fasta, index_path, preset=spec["preset"], k=int(k), w=int(w))
                paf_path = tuning_dir / f"{spec['index_variant']}_k{k}_w{w}.paf"
                seconds = run_mapping(config["tools"].get("minimap2", "minimap2"), spec["preset"], int(config["minimap2"]["threads"]), index_path, query_fasta, paf_path)
                print(f"  mapped tuning reads in {seconds:.2f}s -> {paf_path}", flush=True)
                best = parse_paf_best(paf_path)
                for mapq in config["minimap2"]["mapq_thresholds"]:
                    metrics = _binary_metrics(query_truth, best, int(mapq))
                    rows.append(
                        {
                            "preset": spec["preset"],
                            "base_index_variant": spec["base_index_variant"],
                            "index_variant": spec["index_variant"],
                            "k": k,
                            "w": w,
                            "mapq_threshold": mapq,
                            **metrics,
                        }
                    )

    tuning_path = results_dir / "minimap2_tuning_results.csv"
    _write_csv(tuning_path, rows, ["preset", "base_index_variant", "index_variant", "k", "w", "mapq_threshold", "viral_recall", "background_rejection", "score", "n_viral", "n_background"])
    outputs: dict[str, str] = {"tuning_results": str(tuning_path)}
    for suffix, min_rejection in _minimap2_threshold_policy_specs(config):
        policy_config = _config_with_minimap2_background_rejection(config, min_rejection)
        selected_rows = [_select_minimap2_params(policy_config, rows, spec["index_variant"]) for spec in index_specs]
        selected_path = _selected_params_path(results_dir, suffix)
        _write_csv(selected_path, selected_rows, ["preset", "base_index_variant", "index_variant", "k", "w", "mapq_threshold", "viral_recall", "background_rejection", "score", "selection_rule"])
        outputs[f"selected_params{_output_key_suffix(suffix)}"] = str(selected_path)
    return outputs


def run_minimap2_ani_fast(config: dict[str, Any]) -> dict[str, str]:
    require_tools(config, ["minimap2"])
    results_dir = ensure_dir(Path(config["paths"]["results_dir"]))
    pred_dir = ensure_dir(results_dir / "predictions")
    paf_dir = ensure_dir(results_dir / "paf")
    selected_by_policy = _load_selected_params_by_policy(config, results_dir)
    outputs: dict[str, str] = {}
    speed_rows_by_suffix: dict[str, list[dict[str, Any]]] = {suffix: [] for suffix, _ in _minimap2_threshold_policy_specs(config)}
    mapped_cache: dict[tuple[str, str, str, int, int], tuple[dict[str, dict[str, Any]], float]] = {}
    datasets = {
        "viral_test_fast": (
            Path(config["paths"]["reads_dir"]) / "viral_test_fast_truth.csv",
            Path(config["paths"]["reads_dir"]) / "viral_test_fast_prefixes.fasta",
        ),
        "negative_test_fast": (
            Path(config["paths"]["reads_dir"]) / "negative_test_fast_truth.csv",
            Path(config["paths"]["reads_dir"]) / "negative_test_fast_prefixes.fasta",
        ),
        "wastewater_mixture_fast": (
            Path(config["paths"]["reads_dir"]) / "wastewater_mixture_fast_truth.csv",
            Path(config["paths"]["reads_dir"]) / "wastewater_mixture_fast_prefixes.fasta",
        ),
    }
    final_specs = minimap2_fast_index_specs(config, validation=False)
    for suffix, selected in selected_by_policy.items():
        for spec in final_specs:
            params = selected[spec["index_variant"]]
            k, w, mapq = int(params["k"]), int(params["w"]), int(params["mapq_threshold"])
            index_path = Path(config["paths"]["index_dir"]) / f"{spec['index_variant']}_k{k}_w{w}.mmi"
            source_fasta = Path(config["paths"]["index_fasta_dir"]) / spec["fasta_name"]
            if not index_path.exists():
                build_index(config["tools"].get("minimap2", "minimap2"), source_fasta, index_path, preset=spec["preset"], k=k, w=w)
            for dataset, (truth_path, fasta_path) in datasets.items():
                if not truth_path.exists() or not fasta_path.exists():
                    print(f"Skipping missing FAST dataset {dataset}", flush=True)
                    continue
                truth_rows = _read_csv(truth_path)
                truth_count = len(truth_rows)
                total_bases = sum(len(row.get("sequence", "")) for row in truth_rows)
                cache_key = (spec["preset"], spec["index_variant"], dataset, k, w)
                if cache_key in mapped_cache:
                    best, seconds = mapped_cache[cache_key]
                else:
                    print(f"Mapping ANI FAST {spec['index_variant']}/{dataset}: {truth_count} prefixes", flush=True)
                    paf_path = _final_paf_path(paf_dir, spec["index_variant"], dataset, suffix, k, w)
                    seconds = run_mapping(config["tools"].get("minimap2", "minimap2"), spec["preset"], int(config["minimap2"]["threads"]), index_path, fasta_path, paf_path)
                    best = parse_paf_best(paf_path)
                    mapped_cache[cache_key] = (best, seconds)
                speed_rows_by_suffix[suffix].append(_mapping_speed_row(spec["index_variant"], dataset, k, w, mapq, truth_count, total_bases, seconds))
                prediction_rows = _prediction_rows(truth_rows, best, spec["index_variant"], k, w, mapq)
                pred_path = pred_dir / f"{spec['index_variant']}_{dataset}_predictions{_policy_file_suffix(suffix)}.tsv"
                write_tsv(pred_path, prediction_rows, ANI_BENCHMARK_PREDICTION_COLUMNS)
                outputs[f"{spec['index_variant']}_{dataset}_predictions{_output_key_suffix(suffix)}"] = str(pred_path)

    for suffix, speed_rows in speed_rows_by_suffix.items():
        speed_path = results_dir / f"minimap2_operational_speed{_policy_file_suffix(suffix)}.csv"
        _write_csv(
            speed_path,
            speed_rows,
            [
                "index_variant",
                "dataset",
                "k",
                "w",
                "mapq_threshold",
                "num_reads",
                "num_bases",
                "mapping_seconds",
                "reads_per_second",
                "bases_per_second",
                "estimated_ms_per_read",
            ],
        )
        outputs[f"operational_speed{_output_key_suffix(suffix)}"] = str(speed_path)
    return outputs


def evaluate_minimap2_ani_fast(config: dict[str, Any], plot: bool = False) -> dict[str, str]:
    results_dir = ensure_dir(Path(config["paths"]["results_dir"]))
    pred_dir = results_dir / "predictions"
    outputs: dict[str, str] = {}
    for suffix, _min_rejection in _minimap2_threshold_policy_specs(config):
        outputs.update(_evaluate_minimap2_fast_policy(config, pred_dir, results_dir, suffix=suffix, plot=plot))
    return outputs


def compare_ani_fast_cnn_minimap2_many(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    checkpoints: list[str | Path | None] | None = None,
    plot: bool = False,
    device: str | None = None,
    batch_size: int | None = None,
    reuse_ml_predictions: bool = False,
    include_hybrid: bool = False,
    hybrid_index_variants: str | list[str] | None = None,
    paper_prefix_lengths: str | list[int] | None = None,
) -> dict[str, str]:
    checkpoints = checkpoints or [None] * len(ml_configs)
    if len(checkpoints) != len(ml_configs):
        raise RuntimeError("--checkpoints must have the same number of entries as --ml-configs.")
    for ml_config, checkpoint in zip(ml_configs, checkpoints):
        checkpoint_path = Path(checkpoint) if checkpoint else _default_checkpoint_path(ml_config)
        if not reuse_ml_predictions:
            eval_ani_cnn(ml_config, checkpoint_path, FAST_COMPARISON_DATASETS, device=device, batch_size=batch_size)

    results_dir = ensure_dir(Path(config.get("comparison", {}).get("results_dir", "results/ml_ani_benchmark_fast_comparison")))
    outputs: dict[str, str] = {}
    for suffix, _min_rejection in _fast_comparison_policy_specs(config, ml_configs):
        if include_hybrid:
            outputs.update(_write_fast_hybrid_outputs(config, ml_configs, results_dir, suffix, hybrid_index_variants))
        summary = _combined_fast_summary(config, ml_configs, suffix)
        if include_hybrid:
            summary.extend(_fast_hybrid_summary_rows(results_dir, ml_configs, suffix, hybrid_index_variants))
        summary_path = results_dir / f"adaptive_sampling_summary{_policy_file_suffix(suffix)}.csv"
        _write_csv(
            summary_path,
            summary,
            [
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
            ],
        )
        outputs[f"summary{_output_key_suffix(suffix)}"] = str(summary_path)
    if plot:
        outputs.update(
            _plot_fast_comparison(
                results_dir,
                config,
                ml_configs,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
                paper_prefix_lengths=paper_prefix_lengths,
            )
        )
    return outputs


def compare_ani_fast_cnn_minimap2(
    config: dict[str, Any],
    ml_config: dict[str, Any],
    checkpoint: str | Path | None = None,
    plot: bool = False,
    device: str | None = None,
    batch_size: int | None = None,
    reuse_ml_predictions: bool = False,
    include_hybrid: bool = False,
    hybrid_index_variants: str | list[str] | None = None,
    paper_prefix_lengths: str | list[int] | None = None,
) -> dict[str, str]:
    return compare_ani_fast_cnn_minimap2_many(
        config,
        [ml_config],
        [checkpoint],
        plot=plot,
        device=device,
        batch_size=batch_size,
        reuse_ml_predictions=reuse_ml_predictions,
        include_hybrid=include_hybrid,
        hybrid_index_variants=hybrid_index_variants,
        paper_prefix_lengths=paper_prefix_lengths,
    )


def build_fast_negative_split_rows(config: dict[str, Any], human_rows: list[dict[str, str]] | None = None) -> list[dict[str, Any]]:
    human_rows = human_rows if human_rows is not None else _read_csv(_metadata_output_path(config, "human_viruses_csv", "human_infecting_viruses_fast.csv"))
    human_accessions = {normalize_accession(row.get("accession", "")) for row in human_rows if row.get("accession")}
    existing = _existing_negative_candidates(config)
    other_virus = other_virus_candidate_rows(config, human_accessions)
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in existing + other_virus:
        by_group[row["source_class"]].append(row)
    return split_fast_negative_rows(by_group, config)


def other_virus_candidate_rows(config: dict[str, Any], human_accessions: set[str] | None = None) -> list[dict[str, Any]]:
    human_accessions = human_accessions or set()
    metadata_path = Path(config["inputs"]["refseq_viral_metadata"])
    if not metadata_path.exists():
        raise RuntimeError(f"Missing RefSeq Viral metadata for other_virus pool: {metadata_path}")
    fasta_record_ids = _refseq_fasta_record_ids_by_accession(config)
    rows = []
    for raw in _read_csv(metadata_path):
        row = _normalize_refseq_viral_metadata_row(config, raw)
        accession = normalize_accession(row.get("accession", ""))
        if not accession or accession in human_accessions:
            continue
        sequence_id = fasta_record_ids.get(accession)
        if not sequence_id:
            continue
        row["sequence_id"] = sequence_id
        if is_phage_row(row):
            continue
        if is_plant_virus_like(row):
            continue
        rows.append(row)
    return rows


def _refseq_fasta_record_ids_by_accession(config: dict[str, Any]) -> dict[str, str]:
    fasta_path = Path(config["inputs"]["refseq_viral_fasta"])
    if not fasta_path.exists():
        raise RuntimeError(f"Missing RefSeq Viral FASTA for other_virus pool: {fasta_path}")
    cache_dir = config.get("badread", {}).get("index_cache_dir") or Path(config["paths"].get("cache_dir", ".cache/viral_poc")) / "fasta_indexes"
    index = load_or_build_fasta_index(fasta_path, cache_dir)
    out: dict[str, str] = {}
    for record_id in index:
        out.setdefault(normalize_accession(record_id), record_id)
    return out


def is_plant_virus_like(row: dict[str, Any]) -> bool:
    text = " ".join(
        str(row.get(key, ""))
        for key in ["species", "genus", "family", "host", "organism_name", "genbank_title"]
    ).lower()
    return any(term in text for term in PLANT_VIRUS_TERMS)


def split_fast_negative_rows(by_group: dict[str, list[dict[str, Any]]], config: dict[str, Any]) -> list[dict[str, Any]]:
    seed = int(config["project"].get("seed", 42))
    counts = config.get("negative_controls", {})
    reuse_human = bool(counts.get("reuse_human_negative_for_train_val", False))
    train_counts = counts.get("train_genomes_per_group", {})
    val_counts = counts.get("validation_genomes_per_group", {})
    test_counts = counts.get("test_genomes_per_group", {})
    groups = counts.get("evaluation_groups") or sorted(by_group)
    out: list[dict[str, Any]] = []
    for group in groups:
        candidates = _unique_by_accession(by_group.get(group, []))
        rng = random.Random(f"{seed}|ani_fast|{group}|negative_split")
        rng.shuffle(candidates)
        n_test = min(int(test_counts.get(group, counts.get("test_genomes_per_group_default", 0))), len(candidates))
        test = candidates[:n_test]
        remaining = candidates[n_test:]
        n_val = min(int(val_counts.get(group, counts.get("validation_genomes_per_group_default", 0))), len(remaining))
        val = remaining[:n_val]
        remaining = remaining[n_val:]
        n_train = int(train_counts.get(group, counts.get("train_genomes_per_group_default", len(remaining))))
        train = remaining[: min(n_train, len(remaining))]
        if group == "human" and reuse_human and candidates:
            reuse_row = test[0] if test else candidates[0]
            if not any(row.get("accession") == reuse_row.get("accession") for row in val):
                val.append(reuse_row)
            if not any(row.get("accession") == reuse_row.get("accession") for row in train):
                train.append(reuse_row)
        for split, rows in [("test", test), ("val", val), ("train", train)]:
            for row in rows:
                out.append({**row, "split": f"fast_{split}", "ml_split": split})
    return sorted(out, key=lambda row: (row.get("source_class", ""), row.get("ml_split", ""), row.get("accession", "")))


def prefix_rows_for_read(
    row: dict[str, Any],
    dataset: str,
    parent_read_id: str,
    sequence: str,
    prefix_lengths: Iterable[int],
    viral: bool,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for prefix_len in sorted(int(length) for length in prefix_lengths):
        if len(sequence) < prefix_len:
            continue
        read_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{parent_read_id}|{prefix_len}"))
        out.append(_fast_truth_row(row, dataset, read_id, parent_read_id, sequence[:prefix_len], prefix_len, viral=viral))
    return out


def build_fast_badread_command(config: dict[str, Any], reference: str | Path, seed: int) -> list[str]:
    cfg = config["badread"]
    cmd = [
        config.get("tools", {}).get("badread", "badread"),
        "simulate",
        "--reference",
        str(reference),
        "--quantity",
        f"{cfg.get('coverage', 30)}x",
    ]
    if cfg.get("length_mean") and cfg.get("length_stdev"):
        cmd.extend(["--length", f"{cfg['length_mean']},{cfg['length_stdev']}"])
    cmd.extend(
        [
            "--error_model",
            str(cfg.get("error_model", "nanopore2023")),
            "--qscore_model",
            str(cfg.get("qscore_model", "nanopore2023")),
            "--identity",
            _fast_identity_arg(cfg),
            "--start_adapter_seq",
            str(cfg.get("start_adapter_seq", "")),
            "--end_adapter_seq",
            str(cfg.get("end_adapter_seq", "")),
            "--junk_reads",
            str(cfg.get("junk_reads", 0)),
            "--random_reads",
            str(cfg.get("random_reads", 0)),
            "--chimeras",
            str(cfg.get("chimeras", 0)),
            "--glitches",
            str(cfg.get("glitches", "0,0,0")),
            "--seed",
            str(seed),
        ]
    )
    return cmd


def write_fast_dataset_stats(config: dict[str, Any]) -> dict[str, Path]:
    metadata_dir = ensure_dir(config["paths"]["metadata_dir"])
    outputs: dict[str, Path] = {}
    split_path = _metadata_output_path(config, "split_assignments", "fast_split_assignments.tsv")
    selected_path = _metadata_output_path(config, "selected_genomes_csv", "human_virus_ani_selected_genomes_fast.csv")
    genome_rows: list[dict[str, Any]] = []
    if selected_path.exists():
        for row in _read_csv(selected_path):
            genome_rows.append({**row, "split": row.get("role", ""), "source_class": "target_viral", "negative_group": ""})
    if split_path.exists():
        genome_rows.extend(read_tsv(split_path))
    genome_stats = _genome_stats_rows(genome_rows)
    genome_stats_path = metadata_dir / "fast_genome_stats.csv"
    _write_csv(genome_stats_path, genome_stats, ["split", "source_class", "negative_group", "accessions", "species", "genus", "family"])
    outputs["genome_stats"] = genome_stats_path

    prefix_stats = _prefix_stats_rows(config)
    prefix_stats_path = metadata_dir / "fast_prefix_stats.csv"
    _write_csv(prefix_stats_path, prefix_stats, ["dataset", "source_class", "negative_group", "prefix_length", "rows", "accessions"])
    outputs["prefix_stats"] = prefix_stats_path
    return outputs


def _metadata_output_path(config: dict[str, Any], key: str, default_name: str) -> Path:
    configured = config["paths"].get(key)
    if configured:
        return Path(configured)
    return Path(config["paths"]["metadata_dir"]) / default_name


def _portable_viral_row(config: dict[str, Any], row: dict[str, str]) -> dict[str, str]:
    out = dict(row)
    out["accession"] = normalize_accession(out.get("accession", ""))
    out["fasta_path"] = _portable_fasta_path(config, out.get("fasta_path", ""))
    return out


def _portable_fasta_path(config: dict[str, Any], path: str) -> str:
    if not path:
        return path
    p = Path(path)
    if p.exists():
        return str(p)
    text = path.replace("\\", "/")
    refseq_name = Path(config["inputs"].get("refseq_viral_fasta", "")).name
    if refseq_name and refseq_name in text:
        return str(config["inputs"]["refseq_viral_fasta"])
    marker = "/data/"
    if marker in text:
        candidate = Path(text.split(marker, 1)[1])
        candidate = Path("data") / candidate
        if candidate.exists():
            return str(candidate)
    return path


def _existing_negative_candidates(config: dict[str, Any]) -> list[dict[str, Any]]:
    path = Path(config["inputs"]["characterization_split_assignments"])
    if not path.exists():
        raise RuntimeError(f"Missing characterization split assignments for negative controls: {path}")
    allowed = set(config.get("negative_controls", {}).get("existing_groups", ["bacteria", "human", "fungi", "plant_organelle", "phage", "plant_virus"]))
    rows = []
    for raw in read_tsv(path):
        source_class = raw.get("source_class", "")
        if source_class not in allowed:
            continue
        if not raw.get("accession") or not raw.get("fasta_path"):
            continue
        rows.append(
            {
                "accession": normalize_accession(raw.get("accession", "")),
                "kingdom_class": raw.get("kingdom_class", ""),
                "source_class": source_class,
                "species": raw.get("species", "unknown") or "unknown",
                "genus": raw.get("genus", "unknown") or "unknown",
                "family": raw.get("family", "unknown") or "unknown",
                "phylum": raw.get("phylum", "unknown") or "unknown",
                "source": raw.get("source", "existing_metadata") or "existing_metadata",
                "selection_reason": raw.get("selection_reason", "existing_metadata") or "existing_metadata",
                "fasta_path": _portable_fasta_path(config, raw.get("fasta_path", "")),
                "sequence_id": raw.get("sequence_id", raw.get("accession", "")),
            }
        )
    return rows


def _normalize_refseq_viral_metadata_row(config: dict[str, Any], raw: dict[str, str]) -> dict[str, Any]:
    accession = normalize_accession(raw.get("Accession", raw.get("accession", "")))
    return {
        "accession": accession,
        "kingdom_class": "viral",
        "source_class": "other_virus",
        "species": raw.get("Species") or raw.get("Organism_Name") or "unknown",
        "genus": raw.get("Genus") or "unknown",
        "family": raw.get("Family") or "unknown",
        "phylum": raw.get("Phylum") or "unknown",
        "source": "RefSeq",
        "selection_reason": "ani_fast_other_virus",
        "fasta_path": str(config["inputs"]["refseq_viral_fasta"]),
        "sequence_id": raw.get("Accession", accession),
        "host": raw.get("Host", ""),
        "organism_name": raw.get("Organism_Name", ""),
        "genbank_title": raw.get("GenBank_Title", ""),
    }


def _unique_by_accession(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        accession = normalize_accession(row.get("accession", ""))
        if accession and accession not in out:
            out[accession] = {**row, "accession": accession}
    return sorted(out.values(), key=lambda row: row["accession"])


def _generate_fast_truth_and_prefixes(
    config: dict[str, Any],
    rows: list[dict[str, Any]],
    dataset: str,
    reads_dir: Path,
    viral: bool,
) -> tuple[Path, Path]:
    truth_path = reads_dir / f"{dataset}_truth.csv"
    fasta_path = reads_dir / f"{dataset}_prefixes.fasta"
    if truth_path.exists() and fasta_path.exists():
        print(f"Using existing FAST reads for {dataset}: {truth_path}", flush=True)
        return truth_path, fasta_path
    truth_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        label = row.get("accession") or row.get("species") or f"row_{idx}"
        print(f"[{dataset} {idx + 1}/{len(rows)}] FAST badread for {label}", flush=True)
        max_prefixes = _max_fast_parent_reads_for_dataset(config, dataset)
        reference_records = _badread_reference_records_for_row(config, row, dataset, idx, max_prefixes)
        if not reference_records:
            print(f"Skipping {dataset}/{row.get('accession', '')}: missing sequence", flush=True)
            continue
        fastq = _run_fast_badread_for_reference_records(config, reference_records, dataset, idx, row)
        count = 0
        for read_idx, read_seq in enumerate(_iter_fastq_sequences(fastq)):
            if count >= max_prefixes:
                break
            parent_read_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{dataset}|{row.get('accession')}|{idx}|{read_idx}"))
            truth_rows.extend(prefix_rows_for_read(row, dataset, parent_read_id, read_seq, config["badread"]["prefix_lengths"], viral=viral))
            count += 1
    _write_csv(truth_path, truth_rows, FAST_TRUTH_COLUMNS)
    _write_truth_fasta(fasta_path, truth_rows)
    print(f"Wrote {dataset}: {len(truth_rows)} FAST prefixes", flush=True)
    return truth_path, fasta_path


def _run_fast_badread_for_reference_records(
    config: dict[str, Any],
    records: list[tuple[str, str]],
    dataset: str,
    index: int,
    row: dict[str, Any],
) -> Path:
    cfg = config["badread"]
    tmp_root = ensure_dir(Path(config["paths"]["cache_dir"]) / "badread_fast_tmp" / dataset)
    seed = int(cfg.get("seed", config["project"].get("seed", 42))) + index
    digest_input = "|".join(
        [
            dataset,
            str(index),
            str(row.get("accession", "")),
            str(seed),
            str(cfg.get("coverage", "")),
            str(cfg.get("length_mean", "")),
            str(cfg.get("length_stdev", "")),
            _fast_identity_arg(cfg),
            str(cfg.get("error_model", "")),
            str(cfg.get("qscore_model", "")),
            str(cfg.get("start_adapter_seq", "")),
            str(cfg.get("end_adapter_seq", "")),
            str(cfg.get("junk_reads", "")),
            str(cfg.get("random_reads", "")),
            str(cfg.get("chimeras", "")),
            str(cfg.get("glitches", "")),
            ",".join(f"{name}:{len(sequence)}:{sequence[:24]}" for name, sequence in records),
        ]
    )
    digest = hashlib.blake2b(digest_input.encode("utf-8"), digest_size=16).hexdigest()
    out_fastq = tmp_root / f"{digest}.fastq"
    if out_fastq.exists():
        print(f"  using cached FAST badread FASTQ: {out_fastq}", flush=True)
        return out_fastq
    with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
        ref = Path(tmp) / "reference.fa"
        write_fasta(ref, records)
        cmd = build_fast_badread_command(config, ref, seed)
        print(f"  running FAST badread on {sum(len(sequence) for _, sequence in records)} reference bp", flush=True)
        with open(out_fastq, "w", encoding="utf-8") as handle:
            subprocess.run(cmd, stdout=handle, stderr=subprocess.PIPE, text=True, check=True, env=tool_env(_as_characterization_config(config)))
    return out_fastq


def _fast_identity_arg(cfg: dict[str, Any]) -> str:
    if cfg.get("identity"):
        return str(cfg["identity"])
    return f"{cfg.get('identity_mean', 91)},{cfg.get('identity_max', 96)},{cfg.get('identity_stdev', 3)}"


def _max_fast_parent_reads_for_dataset(config: dict[str, Any], dataset: str) -> int:
    configured = config["badread"].get("max_prefixes_per_genome", {})
    if dataset.startswith("viral_test"):
        key = "viral_test"
    elif dataset.startswith("viral_validation"):
        key = "viral_validation"
    elif dataset.startswith("negative_validation"):
        key = "negative_validation"
    else:
        key = "negative"
    return int(configured.get(key, configured.get("negative", 200)))


def _fast_truth_row(
    row: dict[str, Any],
    dataset: str,
    read_id: str,
    parent_read_id: str,
    sequence: str,
    prefix_len: int,
    viral: bool,
) -> dict[str, Any]:
    source_class = "target_viral" if viral else row.get("source_class", "")
    return {
        "read_id": read_id,
        "parent_read_id": parent_read_id,
        "dataset": dataset,
        "source_accession": row.get("accession", ""),
        "source_class": source_class,
        "negative_group": "" if viral else _negative_group(source_class),
        "species": row.get("species", "unknown"),
        "genus": row.get("genus", "unknown"),
        "family": row.get("family", "unknown"),
        "prefix_length": prefix_len,
        "ani_to_nearest_index": row.get("ani_to_nearest_index", row.get("selection_ani", "")),
        "ani_bin": row.get("ani_index_bin", row.get("selection_ani_bin", "")),
        "sequence": sequence.upper(),
    }


def _write_fast_wastewater_mixture(config: dict[str, Any]) -> tuple[Path, Path]:
    reads_dir = Path(config["paths"]["reads_dir"])
    mix_truth = reads_dir / "wastewater_mixture_fast_truth.csv"
    mix_fasta = reads_dir / "wastewater_mixture_fast_prefixes.fasta"
    if mix_truth.exists() and mix_fasta.exists():
        return mix_truth, mix_fasta
    proportions = config["mixture"]["proportions"]
    total = int(config["mixture"]["total_reads"])
    viral_rows = _read_csv(reads_dir / "viral_test_fast_truth.csv")
    negative_rows = _read_csv(reads_dir / "negative_test_fast_truth.csv")
    by_category: dict[str, list[dict[str, Any]]] = {"viral_removed_test": viral_rows}
    for row in negative_rows:
        by_category.setdefault(row.get("negative_group", row.get("source_class", "background")), []).append(row)
    rng = random.Random(int(config["project"]["seed"]))
    out_rows: list[dict[str, Any]] = []
    for category, proportion in proportions.items():
        rows = by_category.get(category, [])
        if not rows:
            print(f"Mixture category {category} skipped, no FAST rows available", flush=True)
            continue
        n = int(round(total * float(proportion)))
        print(f"FAST mixture category {category}: sampling {n} prefixes from {len(rows)} available", flush=True)
        for idx in range(n):
            row = dict(rng.choice(rows))
            old_parent = row.get("parent_read_id", row.get("read_id", ""))
            row["read_id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, f"fast_mixture|{category}|{idx}|{row['read_id']}"))
            row["parent_read_id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, f"fast_mixture_parent|{category}|{idx}|{old_parent}"))
            row["dataset"] = "wastewater_mixture_fast"
            out_rows.append(row)
    _write_csv(mix_truth, out_rows, FAST_TRUTH_COLUMNS)
    _write_truth_fasta(mix_fasta, out_rows)
    return mix_truth, mix_fasta


def _load_fast_tuning_truth(config: dict[str, Any]) -> list[dict[str, Any]]:
    reads_dir = Path(config["paths"]["reads_dir"])
    rows = _read_csv(reads_dir / "viral_validation_fast_truth.csv")
    negative_validation = reads_dir / "negative_validation_fast_truth.csv"
    if negative_validation.exists():
        rows.extend(_read_csv(negative_validation))
    if not rows:
        raise RuntimeError("No FAST validation tuning reads found. Run script 40 first.")
    return rows


def _load_selected_params_by_policy(config: dict[str, Any], results_dir: Path) -> dict[str, dict[str, dict[str, str]]]:
    out: dict[str, dict[str, dict[str, str]]] = {}
    expected = {spec["index_variant"] for spec in minimap2_fast_index_specs(config, validation=False)}
    for suffix, _min_rejection in _minimap2_threshold_policy_specs(config):
        path = _selected_params_path(results_dir, suffix)
        if not path.exists():
            raise RuntimeError(f"Missing selected minimap2 params: {path}. Run script 41 first.")
        rows = _read_csv(path)
        selected = {row["index_variant"]: row for row in rows}
        missing = sorted(expected - set(selected))
        if missing:
            raise RuntimeError(
                f"Selected minimap2 params are missing current ANI FAST methods in {path}: {', '.join(missing)}. "
                "Rerun script 41 after updating minimap2 presets."
            )
        out[suffix] = selected
    return out


def _evaluate_minimap2_fast_policy(config: dict[str, Any], pred_dir: Path, results_dir: Path, suffix: str, plot: bool) -> dict[str, str]:
    rows: list[dict[str, str]] = []
    for path in _fast_prediction_paths_for_policy(config, pred_dir, suffix):
        file_rows = read_tsv(path)
        rows.extend(file_rows)
    if not rows:
        raise RuntimeError(f"No ANI FAST minimap2 prediction TSV files found for {suffix or 'default'} under {pred_dir}. Run script 42 first.")
    metric_rows = _legacy_metric_dataset_rows(rows)
    viral_recall = _viral_recall_by_ani(metric_rows)
    background = _background_rejection_by_group(metric_rows)
    enrichment = _wastewater_enrichment(metric_rows)
    speed = _legacy_metric_speed_rows(_read_optional_csv(results_dir / f"minimap2_operational_speed{_policy_file_suffix(suffix)}.csv"))
    summary = _adaptive_sampling_poc_summary(enrichment, background, speed)
    viral_path = results_dir / f"viral_recall_by_ani{_policy_file_suffix(suffix)}.csv"
    background_path = results_dir / f"background_rejection_by_group{_policy_file_suffix(suffix)}.csv"
    enrichment_path = results_dir / f"wastewater_enrichment{_policy_file_suffix(suffix)}.csv"
    summary_path = results_dir / f"adaptive_sampling_poc_summary{_policy_file_suffix(suffix)}.csv"
    _write_csv(viral_path, viral_recall, ["index_variant", "prefix_length", "ani_bin", "n", "viral_recall"])
    _write_csv(background_path, background, ["index_variant", "prefix_length", "negative_group", "n", "background_rejection"])
    _write_csv(enrichment_path, enrichment, ["index_variant", "prefix_length", "viral_input", "viral_kept", "total_input", "total_kept", "viral_fraction_before", "viral_fraction_after", "enrichment_factor", "viral_recall"])
    _write_csv(
        summary_path,
        summary,
        [
            "index_variant",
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
        ],
    )
    key_suffix = _output_key_suffix(suffix)
    outputs = {
        f"viral_recall_by_ani{key_suffix}": str(viral_path),
        f"background_rejection_by_group{key_suffix}": str(background_path),
        f"wastewater_enrichment{key_suffix}": str(enrichment_path),
        f"adaptive_sampling_poc_summary{key_suffix}": str(summary_path),
    }
    if plot:
        outputs.update({key: str(value) for key, value in _plot_ani_benchmark(config, viral_recall, background, enrichment, speed, suffix=suffix).items()})
    return outputs


def _fast_prediction_paths_for_policy(config: dict[str, Any], pred_dir: Path, suffix: str) -> list[Path]:
    datasets = ["viral_test_fast", "negative_test_fast", "wastewater_mixture_fast"]
    paths: list[Path] = []
    missing: list[Path] = []
    for spec in minimap2_fast_index_specs(config, validation=False):
        for dataset in datasets:
            path = pred_dir / f"{spec['index_variant']}_{dataset}_predictions{_policy_file_suffix(suffix)}.tsv"
            if path.exists():
                paths.append(path)
            else:
                missing.append(path)
    if not paths:
        return paths
    if missing:
        examples = ", ".join(str(path) for path in missing[:3])
        raise RuntimeError(
            f"Missing {len(missing)} ANI FAST minimap2 prediction files for {suffix or 'default'}; "
            f"examples: {examples}. Rerun script 42 after updating minimap2 presets."
        )
    return paths


def _legacy_metric_dataset_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    out = []
    for row in rows:
        dataset = FAST_LEGACY_DATASET_MAP.get(row.get("dataset", ""), row.get("dataset", ""))
        out.append({**row, "dataset": dataset})
    return out


def _legacy_metric_speed_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [{**row, "dataset": FAST_LEGACY_DATASET_MAP.get(row.get("dataset", ""), row.get("dataset", ""))} for row in rows]


def _configured_fast_index_variants(config: dict[str, Any]) -> set[str]:
    return {spec["index_variant"] for spec in minimap2_fast_index_specs(config, validation=False)}


def _fast_comparison_policy_specs(config: dict[str, Any], ml_configs: list[dict[str, Any]]) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    seen: set[str] = set()
    for suffix, value in _minimap2_threshold_policy_specs(config):
        if suffix not in seen:
            seen.add(suffix)
            out.append((suffix, value))
    for ml_config in ml_configs:
        for suffix, value in _threshold_policy_specs(ml_config):
            if suffix not in seen:
                seen.add(suffix)
                out.append((suffix, value))
    return out


def _combined_fast_summary(config: dict[str, Any], ml_configs: list[dict[str, Any]], policy_suffix: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    configured_minimap2 = _configured_fast_index_variants(config)
    minimap2_path = Path(config["paths"]["results_dir"]) / f"adaptive_sampling_poc_summary{_policy_file_suffix(policy_suffix)}.csv"
    if minimap2_path.exists():
        rows.extend({**row, "method": row["index_variant"]} for row in _read_csv(minimap2_path) if row.get("index_variant") in configured_minimap2)
    for ml_config in ml_configs:
        model_name = str(ml_config["model"]["name"])
        metrics_path = Path(ml_config["outputs"]["root"]) / "metrics" / f"wastewater_mixture_fast_{model_name}_metrics{_ml_policy_file_suffix(policy_suffix)}.csv"
        speed_path = Path(ml_config["outputs"]["root"]) / "metrics" / f"{model_name}_speed.csv"
        cnn_metrics = _read_csv(metrics_path)
        speed_rows = _read_csv(speed_path)
        speed = next((row for row in speed_rows if row.get("dataset") == "wastewater_mixture_fast"), {})
        for row in cnn_metrics:
            rows.append(
                {
                    "method": model_name,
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
    return rows


def resolve_fast_hybrid_index_variants(config: dict[str, Any], requested: str | list[str] | None = None, policy_suffix: str = "") -> list[str]:
    requested_items = _normalize_hybrid_index_variant_request(requested)
    final_specs = minimap2_fast_index_specs(config, validation=False)
    valid = {spec["index_variant"]: spec for spec in final_specs}
    fair = [spec["index_variant"] for spec in final_specs if spec.get("base_index_variant") != "all_human"]
    if not requested_items or requested_items == ["best_fair"]:
        selected = _load_selected_params_by_policy(config, Path(config["paths"]["results_dir"])).get(policy_suffix, {})
        scored = [
            (
                float(selected.get(index_variant, {}).get("score", "-inf")),
                index_variant,
            )
            for index_variant in fair
            if index_variant in selected
        ]
        if not scored:
            raise RuntimeError("No fair minimap2 selected-parameter rows are available for hybrid best_fair.")
        return [max(scored, key=lambda item: (item[0], item[1]))[1]]
    if requested_items == ["all_fair"]:
        if not fair:
            raise RuntimeError("No fair minimap2 index variants are configured for hybrid all_fair.")
        return fair
    missing = [item for item in requested_items if item not in valid]
    if missing:
        raise RuntimeError(f"Unknown hybrid minimap2 index variant(s): {', '.join(missing)}")
    return requested_items


def _normalize_hybrid_index_variant_request(requested: str | list[str] | None) -> list[str]:
    if requested is None:
        return ["best_fair"]
    if isinstance(requested, str):
        return [item.strip() for item in requested.split(",") if item.strip()]
    return [str(item).strip() for item in requested if str(item).strip()]


def custom_fasta_read_bin_rows(record_id: str, sequence: str, bins: Iterable[int], dataset: str = "custom_fasta") -> list[dict[str, Any]]:
    sequence = str(sequence).upper()
    read_length = len(sequence)
    out: list[dict[str, Any]] = []
    previous_cap = 0
    for bin_length in sorted(int(value) for value in bins):
        if bin_length <= 0:
            continue
        if read_length <= previous_cap:
            previous_cap = bin_length
            continue
        effective_length = min(read_length, bin_length)
        if effective_length <= 0:
            previous_cap = bin_length
            continue
        read_id = f"{record_id}__bin{bin_length}__len{effective_length}"
        out.append(
            {
                "read_id": read_id,
                "dataset": dataset,
                "parent_read_id": record_id,
                "source_accession": record_id,
                "source_class": "unknown",
                "negative_group": "",
                "species": "unknown",
                "genus": "unknown",
                "family": "unknown",
                "label": 0,
                "prefix_length": bin_length,
                "bin_length": bin_length,
                "effective_prefix_length": effective_length,
                "read_length": read_length,
                "ani_to_nearest_index": "",
                "ani_bin": "",
                "sequence": sequence[:effective_length],
            }
        )
        previous_cap = bin_length
    return out


def _custom_fasta_log(message: str, *, verbose: bool) -> None:
    if verbose:
        print(f"[custom-fasta] {message}", flush=True)


def evaluate_custom_fasta_checkv_fast(
    fasta: str | Path,
    minimap2_config: dict[str, Any],
    ml_config: dict[str, Any],
    checkpoint: str | Path | None,
    output_dir: str | Path,
    *,
    bins: str | list[int] = "400,800",
    hybrid_index_variants: str | list[str] | None = "best_fair",
    dataset: str = "custom_fasta",
    device: str | None = None,
    batch_size: int | None = None,
    max_reads: int | None = None,
    force: bool = False,
    plot: bool = False,
    verbose: bool = True,
    progress_every: int = 100000,
) -> dict[str, str]:
    fasta = Path(fasta)
    if not fasta.exists():
        raise RuntimeError(f"Input FASTA does not exist: {fasta}")
    output_root = Path(output_dir)
    paths = _custom_fasta_output_paths(output_root)
    if plot and not force and paths["summary"].exists():
        _custom_fasta_log(f"existing custom FASTA summary found; refreshing plots only: {paths['summary']}", verbose=verbose)
        outputs = {key: str(value) for key, value in paths.items()}
        outputs.update({key: str(value) for key, value in _plot_custom_fasta_summary(paths["summary"], output_root).items()})
        return outputs
    _check_custom_fasta_outputs(paths, force=force)
    ensure_dir(output_root)
    ensure_dir(output_root / "paf")
    bin_lengths = _parse_fast_paper_prefix_lengths(bins)
    checkpoint_path = Path(checkpoint) if checkpoint is not None else _default_checkpoint_path(ml_config)
    if not checkpoint_path.exists():
        raise RuntimeError(f"CNN checkpoint does not exist: {checkpoint_path}")
    progress_interval = max(0, int(progress_every or 0))
    _custom_fasta_log(f"starting evaluation: fasta={fasta}", verbose=verbose)
    _custom_fasta_log(f"bins={','.join(str(value) for value in bin_lengths)} output_dir={output_root}", verbose=verbose)

    input_reads_total, eval_rows_total, bases_total = _write_custom_fasta_eval_inputs(
        fasta,
        paths["eval_rows"],
        paths["prefix_fasta"],
        bin_lengths,
        dataset=dataset,
        max_reads=max_reads,
        verbose=verbose,
        progress_every=progress_interval,
    )
    _custom_fasta_log(
        f"prepared {eval_rows_total:,} evaluated read starts from {input_reads_total:,} input reads ({bases_total:,} bases)",
        verbose=verbose,
    )
    index_variant, k, w, mapq, mapping_seconds = _run_custom_fasta_minimap2(
        minimap2_config,
        paths["prefix_fasta"],
        paths["eval_rows"],
        paths["minimap2_predictions"],
        output_root / "paf",
        dataset,
        hybrid_index_variants,
        verbose=verbose,
    )
    _custom_fasta_log(f"minimap2 complete: index={index_variant} k={k} w={w} mapq>={mapq} seconds={mapping_seconds:.2f}", verbose=verbose)
    thresholds = _custom_fasta_cnn_thresholds(ml_config, checkpoint_path, device=device, batch_size=batch_size, verbose=verbose)
    cnn_speed = _predict_custom_fasta_cnn(
        ml_config,
        checkpoint_path,
        paths["eval_rows"],
        paths["cnn_predictions"],
        thresholds,
        device=device,
        batch_size=batch_size,
        verbose=verbose,
        progress_every=progress_interval,
    )
    _custom_fasta_log(
        f"CNN complete: {cnn_speed['num_reads']:,} rows at {cnn_speed['reads_per_second']} rows/s on {cnn_speed['device']}",
        verbose=verbose,
    )
    _write_custom_fasta_hybrid_predictions(
        paths["minimap2_predictions"],
        paths["cnn_predictions"],
        paths["hybrid_predictions"],
        str(ml_config["model"]["name"]),
        index_variant,
        verbose=verbose,
        progress_every=progress_interval,
    )
    summary_rows = custom_fasta_viral_call_summary_rows(
        paths["minimap2_predictions"],
        paths["cnn_predictions"],
        paths["hybrid_predictions"],
        input_reads_total=input_reads_total,
    )
    _write_csv(paths["summary"], summary_rows, CUSTOM_FASTA_SUMMARY_FIELDS)
    _custom_fasta_log(f"wrote viral call summary: {paths['summary']}", verbose=verbose)
    metadata = {
        "fasta": str(fasta),
        "dataset": dataset,
        "bins": bin_lengths,
        "input_reads_total": input_reads_total,
        "evaluated_prefix_rows": eval_rows_total,
        "evaluated_bases": bases_total,
        "minimap2_index_variant": index_variant,
        "minimap2_k": k,
        "minimap2_w": w,
        "minimap2_mapq_threshold": mapq,
        "minimap2_mapping_seconds": mapping_seconds,
        "cnn_model": str(ml_config["model"]["name"]),
        "cnn_checkpoint": str(checkpoint_path),
        "cnn_speed": cnn_speed,
        "git_commit": get_git_commit(),
    }
    with open(paths["metadata"], "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
    _custom_fasta_log(f"wrote metadata: {paths['metadata']}", verbose=verbose)
    outputs = {key: str(value) for key, value in paths.items()}
    if plot:
        _custom_fasta_log("rendering summary plots", verbose=verbose)
        outputs.update({key: str(value) for key, value in _plot_custom_fasta_summary(paths["summary"], output_root).items()})
    _custom_fasta_log("finished custom FASTA evaluation", verbose=verbose)
    return outputs


def _custom_fasta_output_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "prefix_fasta": output_dir / "custom_eval_prefixes.fasta",
        "eval_rows": output_dir / "custom_eval_rows.tsv",
        "minimap2_predictions": output_dir / "minimap2_predictions.tsv",
        "cnn_predictions": output_dir / "cnn_predictions.tsv",
        "hybrid_predictions": output_dir / "hybrid_predictions.tsv",
        "summary": output_dir / "viral_call_summary.csv",
        "metadata": output_dir / "run_metadata.json",
    }


def _check_custom_fasta_outputs(paths: dict[str, Path], *, force: bool) -> None:
    existing = [path for path in paths.values() if path.exists()]
    if existing and not force:
        rendered = ", ".join(str(path) for path in existing[:5])
        raise RuntimeError(f"Custom FASTA output files already exist. Use --force to overwrite. Existing: {rendered}")


def _write_custom_fasta_eval_inputs(
    fasta: Path,
    eval_rows_path: Path,
    prefix_fasta_path: Path,
    bins: list[int],
    *,
    dataset: str,
    max_reads: int | None,
    verbose: bool,
    progress_every: int,
) -> tuple[int, int, int]:
    ensure_dir(eval_rows_path.parent)
    input_reads_total = 0
    eval_rows_total = 0
    bases_total = 0
    seen_parent_ids: dict[str, int] = defaultdict(int)
    _custom_fasta_log(f"streaming FASTA and writing evaluated starts: {eval_rows_path}", verbose=verbose)
    with open_text(eval_rows_path, "wt") as row_handle, open(prefix_fasta_path, "w", encoding="utf-8") as fasta_handle:
        writer = csv.DictWriter(row_handle, fieldnames=CUSTOM_FASTA_EVAL_FIELDS, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for record in iter_fasta(fasta):
            if max_reads is not None and input_reads_total >= int(max_reads):
                break
            input_reads_total += 1
            seen_parent_ids[record.record_id] += 1
            parent_id = record.record_id if seen_parent_ids[record.record_id] == 1 else f"{record.record_id}__copy{seen_parent_ids[record.record_id]}"
            for row in custom_fasta_read_bin_rows(parent_id, record.sequence, bins, dataset=dataset):
                writer.writerow({field: row.get(field, "") for field in CUSTOM_FASTA_EVAL_FIELDS})
                fasta_handle.write(f">{row['read_id']}\n")
                sequence = str(row["sequence"])
                for start in range(0, len(sequence), 80):
                    fasta_handle.write(sequence[start : start + 80] + "\n")
                eval_rows_total += 1
                bases_total += len(sequence)
            if progress_every and input_reads_total % progress_every == 0:
                _custom_fasta_log(
                    f"streamed {input_reads_total:,} reads -> {eval_rows_total:,} evaluated starts",
                    verbose=verbose,
                )
    return input_reads_total, eval_rows_total, bases_total


def _iter_tsv_rows(path: str | Path) -> Iterable[dict[str, str]]:
    with open_text(path, "rt") as handle:
        yield from csv.DictReader(handle, delimiter="\t")


def _run_custom_fasta_minimap2(
    config: dict[str, Any],
    prefix_fasta: Path,
    eval_rows_path: Path,
    output_path: Path,
    paf_dir: Path,
    dataset: str,
    hybrid_index_variants: str | list[str] | None,
    verbose: bool,
) -> tuple[str, int, int, int, float]:
    require_tools(config, ["minimap2"])
    resolved = resolve_fast_hybrid_index_variants(config, hybrid_index_variants, "")
    if len(resolved) != 1:
        raise RuntimeError("Custom FASTA evaluation supports exactly one minimap2 hybrid index variant.")
    index_variant = resolved[0]
    spec = next((item for item in minimap2_fast_index_specs(config, validation=False) if item["index_variant"] == index_variant), None)
    if spec is None:
        raise RuntimeError(f"Could not resolve minimap2 index variant: {index_variant}")
    selected = _load_selected_params_by_policy(config, Path(config["paths"]["results_dir"])).get("", {})
    if index_variant not in selected:
        raise RuntimeError(f"Selected minimap2 params are missing {index_variant} in {config['paths']['results_dir']}")
    params = selected[index_variant]
    k, w, mapq = int(params["k"]), int(params["w"]), int(params["mapq_threshold"])
    index_path = Path(config["paths"]["index_dir"]) / f"{index_variant}_k{k}_w{w}.mmi"
    source_fasta = Path(config["paths"]["index_fasta_dir"]) / spec["fasta_name"]
    if not index_path.exists():
        _custom_fasta_log(f"building minimap2 index: {index_path}", verbose=verbose)
        build_index(config["tools"].get("minimap2", "minimap2"), source_fasta, index_path, preset=spec["preset"], k=k, w=w)
    else:
        _custom_fasta_log(f"using existing minimap2 index: {index_path}", verbose=verbose)
    paf_path = ensure_dir(paf_dir) / f"{index_variant}_{dataset}_custom_fasta.paf"
    _custom_fasta_log(f"running minimap2 on evaluated starts: paf={paf_path}", verbose=verbose)
    mapping_seconds = run_mapping(config["tools"].get("minimap2", "minimap2"), spec["preset"], int(config["minimap2"]["threads"]), index_path, prefix_fasta, paf_path)
    alignments = parse_paf_best(paf_path)
    _custom_fasta_log(f"parsed {len(alignments):,} best minimap2 alignments", verbose=verbose)
    ensure_dir(output_path.parent)
    with open_text(output_path, "wt") as handle:
        writer = csv.DictWriter(handle, fieldnames=CUSTOM_FASTA_MINIMAP2_FIELDS, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in _iter_tsv_rows(eval_rows_path):
            read_id = row["read_id"]
            aln = alignments.get(read_id, {})
            mapped = bool(aln)
            read_mapq = int(aln.get("mapq", 0))
            writer.writerow(
                {
                    "method": "minimap2",
                    "index_variant": index_variant,
                    "k": k,
                    "w": w,
                    "mapq_threshold": mapq,
                    "read_id": read_id,
                    "dataset": row.get("dataset", ""),
                    "source_accession": row.get("source_accession", ""),
                    "source_class": row.get("source_class", ""),
                    "negative_group": row.get("negative_group", ""),
                    "species": row.get("species", ""),
                    "genus": row.get("genus", ""),
                    "family": row.get("family", ""),
                    "prefix_length": row.get("prefix_length", ""),
                    "ani_to_nearest_index": row.get("ani_to_nearest_index", ""),
                    "ani_bin": row.get("ani_bin", ""),
                    "mapped": int(mapped),
                    "mapq": read_mapq,
                    "decision": int(mapped and read_mapq >= mapq),
                    "parent_read_id": row.get("parent_read_id", ""),
                    "bin_length": row.get("bin_length", row.get("prefix_length", "")),
                    "effective_prefix_length": row.get("effective_prefix_length", ""),
                    "read_length": row.get("read_length", ""),
                }
            )
    _custom_fasta_log(f"wrote minimap2 predictions: {output_path}", verbose=verbose)
    return index_variant, k, w, mapq, mapping_seconds


def _custom_fasta_cnn_thresholds(
    ml_config: dict[str, Any],
    checkpoint: str | Path,
    *,
    device: str | None,
    batch_size: int | None,
    verbose: bool,
) -> dict[int, float]:
    model_name = str(ml_config["model"]["name"])
    threshold_path = Path(ml_config["outputs"]["root"]) / "metrics" / f"{model_name}_thresholds.csv"
    if threshold_path.exists():
        _custom_fasta_log(f"loading CNN thresholds: {threshold_path}", verbose=verbose)
        rows = _read_csv(threshold_path)
        return {int(row["prefix_length"]): float(row["threshold"]) for row in rows}
    _custom_fasta_log("threshold file missing; predicting validation set to select CNN thresholds", verbose=verbose)
    val_rows, _speed = predict_ani_dataset(ml_config, checkpoint, "val", device=device, batch_size=batch_size)
    threshold_specs = _threshold_policy_specs(ml_config)
    suffix, min_rejection = threshold_specs[0]
    if suffix:
        raise RuntimeError("Custom FASTA evaluation currently expects the default CNN threshold policy first.")
    policy_config = _config_with_background_rejection(ml_config, min_rejection)
    thresholds, _threshold_rows = select_adaptive_thresholds(val_rows, policy_config)
    return thresholds


def _predict_custom_fasta_cnn(
    ml_config: dict[str, Any],
    checkpoint: str | Path,
    eval_rows_path: Path,
    output_path: Path,
    thresholds: dict[int, float],
    *,
    device: str | None,
    batch_size: int | None,
    verbose: bool,
    progress_every: int,
) -> dict[str, Any]:
    torch = require_torch()
    chosen_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    _custom_fasta_log(f"loading CNN checkpoint on {chosen_device}: {checkpoint}", verbose=verbose)
    module = AniBinaryLightningModule.load_from_checkpoint(str(checkpoint), config=ml_config, map_location=chosen_device)
    module.to(chosen_device)
    module.eval()
    effective_batch_size = int(batch_size or ml_config.get("evaluation", {}).get("batch_size", ml_config["training"]["batch_size"]))
    _custom_fasta_log(f"predicting CNN rows with batch_size={effective_batch_size}", verbose=verbose)
    num_rows = 0
    num_bases = 0
    feature_seconds = 0.0
    forward_seconds = 0.0
    last_logged_rows = 0
    total_start = time.perf_counter()
    ensure_dir(output_path.parent)
    with open_text(output_path, "wt") as handle:
        writer = csv.DictWriter(handle, fieldnames=CUSTOM_FASTA_CNN_FIELDS, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        batch_rows: list[dict[str, Any]] = []

        def flush_batch() -> None:
            nonlocal feature_seconds, forward_seconds, num_rows, num_bases, last_logged_rows
            if not batch_rows:
                return
            chunk = list(batch_rows)
            batch_rows.clear()
            t0 = time.perf_counter()
            tensor_batch = tensorize_batch(chunk, ml_config["model"]["type"], ml_config["model"])
            tensor_batch["prefix_lengths"] = [int(item["prefix_length"]) for item in chunk]
            tensor_batch = {key: value.to(chosen_device) if hasattr(value, "to") else value for key, value in tensor_batch.items()}
            if chosen_device.type == "cuda":
                torch.cuda.synchronize(chosen_device)
            feature_seconds += time.perf_counter() - t0
            t1 = time.perf_counter()
            with torch.no_grad():
                logits = module(tensor_batch)
                probs = torch.sigmoid(logits)
            if chosen_device.type == "cuda":
                torch.cuda.synchronize(chosen_device)
            forward_seconds += time.perf_counter() - t1
            for row, logit, prob in zip(chunk, logits.detach().cpu().tolist(), probs.detach().cpu().tolist()):
                prefix_length = int(row["prefix_length"])
                threshold = float(thresholds.get(prefix_length, 0.5))
                sequence = str(row.get("sequence", ""))
                num_rows += 1
                num_bases += len(sequence)
                writer.writerow(
                    {
                        "method": ml_config["model"]["name"],
                        "read_id": row.get("read_id", ""),
                        "dataset": row.get("dataset", ""),
                        "source_accession": row.get("source_accession", ""),
                        "source_class": row.get("source_class", ""),
                        "negative_group": row.get("negative_group", ""),
                        "species": row.get("species", "unknown"),
                        "genus": row.get("genus", "unknown"),
                        "family": row.get("family", "unknown"),
                        "prefix_length": prefix_length,
                        "ani_to_nearest_index": row.get("ani_to_nearest_index", ""),
                        "ani_bin": row.get("ani_bin", ""),
                        "label": int(row.get("label", 0) or 0),
                        "logit": float(logit),
                        "probability": float(prob),
                        "threshold": threshold,
                        "decision": int(float(prob) >= threshold),
                        "parent_read_id": row.get("parent_read_id", ""),
                        "bin_length": row.get("bin_length", row.get("prefix_length", "")),
                        "effective_prefix_length": row.get("effective_prefix_length", ""),
                        "read_length": row.get("read_length", ""),
                    }
                )
            if progress_every and num_rows - last_logged_rows >= progress_every:
                elapsed = max(time.perf_counter() - total_start, 1e-9)
                _custom_fasta_log(
                    f"CNN predicted {num_rows:,} rows ({num_rows / elapsed:.1f} rows/s)",
                    verbose=verbose,
                )
                last_logged_rows = num_rows

        for raw_row in _iter_tsv_rows(eval_rows_path):
            row = dict(raw_row)
            row["label"] = int(row.get("label", 0) or 0)
            row["prefix_length"] = int(row["prefix_length"])
            batch_rows.append(row)
            if len(batch_rows) >= effective_batch_size:
                flush_batch()
        flush_batch()
    total_seconds = time.perf_counter() - total_start
    return {
        "num_reads": num_rows,
        "num_bases": num_bases,
        "batch_size": effective_batch_size,
        "device": str(chosen_device),
        "feature_extraction_seconds": f"{feature_seconds:.6f}",
        "model_forward_seconds": f"{forward_seconds:.6f}",
        "total_seconds": f"{total_seconds:.6f}",
        "reads_per_second": f"{(num_rows / total_seconds) if total_seconds else 0.0:.3f}",
        "bases_per_second": f"{(num_bases / total_seconds) if total_seconds else 0.0:.3f}",
    }


def _write_custom_fasta_hybrid_predictions(
    minimap2_path: Path,
    cnn_path: Path,
    output_path: Path,
    cnn_model: str,
    index_variant: str,
    verbose: bool,
    progress_every: int,
) -> None:
    method = _fast_hybrid_method_name(index_variant, cnn_model)
    ensure_dir(output_path.parent)
    _custom_fasta_log(f"combining minimap2 and CNN calls into ViroCatch: {output_path}", verbose=verbose)
    rows_written = 0
    with open_text(output_path, "wt") as handle:
        writer = csv.DictWriter(handle, fieldnames=CUSTOM_FASTA_HYBRID_FIELDS, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        mm_iter = iter(_iter_tsv_rows(minimap2_path))
        cnn_iter = iter(_iter_tsv_rows(cnn_path))
        while True:
            try:
                mm_row = next(mm_iter)
            except StopIteration:
                try:
                    next(cnn_iter)
                except StopIteration:
                    break
                raise RuntimeError("CNN custom predictions contain extra rows not present in minimap2 predictions.")
            try:
                cnn_row = next(cnn_iter)
            except StopIteration as exc:
                raise RuntimeError("Minimap2 custom predictions contain extra rows not present in CNN predictions.") from exc
            key_mm = (mm_row.get("dataset", ""), mm_row.get("read_id", ""), int(mm_row.get("prefix_length", 0) or 0))
            key_cnn = (cnn_row.get("dataset", ""), cnn_row.get("read_id", ""), int(cnn_row.get("prefix_length", 0) or 0))
            if key_mm != key_cnn:
                raise RuntimeError(f"Custom hybrid prediction row mismatch: minimap2={key_mm} CNN={key_cnn}")
            mm_decision = _coerce_int(mm_row.get("decision", 0))
            cnn_decision = _coerce_int(cnn_row.get("decision", 0))
            rescued = int(mm_decision == 0 and cnn_decision == 1)
            writer.writerow(
                {
                    "method": method,
                    "index_variant": index_variant,
                    "cnn_model": cnn_model,
                    "read_id": mm_row.get("read_id", ""),
                    "dataset": mm_row.get("dataset", ""),
                    "source_accession": mm_row.get("source_accession", cnn_row.get("source_accession", "")),
                    "source_class": mm_row.get("source_class", cnn_row.get("source_class", "")),
                    "negative_group": mm_row.get("negative_group", cnn_row.get("negative_group", "")),
                    "species": mm_row.get("species", cnn_row.get("species", "")),
                    "genus": mm_row.get("genus", cnn_row.get("genus", "")),
                    "family": mm_row.get("family", cnn_row.get("family", "")),
                    "prefix_length": int(mm_row.get("prefix_length", 0) or 0),
                    "ani_to_nearest_index": mm_row.get("ani_to_nearest_index", cnn_row.get("ani_to_nearest_index", "")),
                    "ani_bin": mm_row.get("ani_bin", cnn_row.get("ani_bin", "")),
                    "label": _coerce_int(cnn_row.get("label", 0)),
                    "minimap2_mapped": _coerce_int(mm_row.get("mapped", 0)),
                    "minimap2_mapq": _coerce_int(mm_row.get("mapq", 0)),
                    "minimap2_decision": mm_decision,
                    "cnn_probability": _coerce_float(cnn_row.get("probability", 0.0)),
                    "cnn_threshold": _coerce_float(cnn_row.get("threshold", 0.5)),
                    "cnn_decision": cnn_decision,
                    "decision": 1 if mm_decision == 1 else cnn_decision,
                    "rescued_by_cnn": rescued,
                    "cnn_rescued_true_positive": "",
                    "cnn_rescued_false_positive": "",
                    "parent_read_id": mm_row.get("parent_read_id", cnn_row.get("parent_read_id", "")),
                    "bin_length": mm_row.get("bin_length", cnn_row.get("bin_length", "")),
                    "effective_prefix_length": mm_row.get("effective_prefix_length", cnn_row.get("effective_prefix_length", "")),
                    "read_length": mm_row.get("read_length", cnn_row.get("read_length", "")),
                }
            )
            rows_written += 1
            if progress_every and rows_written % progress_every == 0:
                _custom_fasta_log(f"merged {rows_written:,} ViroCatch rows", verbose=verbose)
    _custom_fasta_log(f"wrote {rows_written:,} ViroCatch rows", verbose=verbose)


def custom_fasta_viral_call_summary_rows(
    minimap2_path: Path,
    cnn_path: Path,
    hybrid_path: Path,
    *,
    input_reads_total: int,
) -> list[dict[str, Any]]:
    accum: dict[tuple[str, int], dict[str, int]] = defaultdict(lambda: {"eligible_reads": 0, "viral_calls": 0, "minimap2_positive": 0, "cnn_rescued_positive": 0})
    for method, path in [("minimap2", minimap2_path), ("CNN", cnn_path), ("ViroCatch", hybrid_path)]:
        for row in _iter_tsv_rows(path):
            bin_length = int(row.get("bin_length", row.get("prefix_length", 0)) or 0)
            key = (method, bin_length)
            accum[key]["eligible_reads"] += 1
            accum[key]["viral_calls"] += _coerce_int(row.get("decision", 0))
            if method == "ViroCatch":
                accum[key]["minimap2_positive"] += _coerce_int(row.get("minimap2_decision", 0))
                accum[key]["cnn_rescued_positive"] += _coerce_int(row.get("rescued_by_cnn", 0))
    method_order = {"minimap2": 0, "CNN": 1, "ViroCatch": 2}
    out = []
    for method, bin_length in sorted(accum, key=lambda item: (method_order.get(item[0], 99), item[1])):
        values = accum[(method, bin_length)]
        eligible = values["eligible_reads"]
        viral_calls = values["viral_calls"]
        out.append(
            {
                "method": method,
                "bin_length": bin_length,
                "input_reads_total": input_reads_total,
                "eligible_reads": eligible,
                "viral_calls": viral_calls,
                "viral_fraction_eligible": f"{(viral_calls / eligible) if eligible else 0.0:.6f}",
                "viral_fraction_all_reads": f"{(viral_calls / input_reads_total) if input_reads_total else 0.0:.6f}",
                "minimap2_positive": values["minimap2_positive"] if method == "ViroCatch" else "",
                "cnn_rescued_positive": values["cnn_rescued_positive"] if method == "ViroCatch" else "",
            }
        )
    return out


def _plot_custom_fasta_summary(summary_path: Path, output_dir: Path) -> dict[str, Path]:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for plotting custom FASTA summaries.") from exc
    rows = _read_csv(summary_path)
    metadata = _custom_fasta_plot_metadata(output_dir)
    input_reads_total = _custom_fasta_total_reads(rows, metadata)
    dataset_label = _custom_fasta_dataset_label(metadata)
    outputs: dict[str, Path] = {}
    specs = [
        ("viral_calls", "viral calls", output_dir / "viral_calls_by_bin.png"),
        ("viral_fraction_all_reads", "viral calls / all input reads", output_dir / "viral_fraction_by_bin.png"),
        ("viral_fraction_eligible", "viral calls / eligible reads", output_dir / "viral_fraction_eligible_by_bin.png"),
    ]
    method_order = {"minimap2": 0, "CNN": 1, "ViroCatch": 2}
    methods = sorted({row["method"] for row in rows}, key=lambda method: method_order.get(method, 99))
    bins = sorted({int(row["bin_length"]) for row in rows})
    for metric, ylabel, output in specs:
        fraction_metric = metric.startswith("viral_fraction")
        fig, ax = plt.subplots(1, 1, figsize=(7.2, 4.8))
        width = 0.82 / max(1, len(methods))
        for method_index, method in enumerate(methods):
            by_bin = {int(row["bin_length"]): row for row in rows if row["method"] == method}
            x_values = [index + method_index * width for index in range(len(bins))]
            raw_values = [str(by_bin[bin_length][metric]) if bin_length in by_bin else "" for bin_length in bins]
            total_fraction_values = [str(by_bin[bin_length].get("viral_fraction_all_reads", "")) if bin_length in by_bin else "" for bin_length in bins]
            heights = [
                (float(value) * 100.0 if fraction_metric else float(value)) if value else 0.0
                for value in raw_values
            ]
            labels = (
                [_custom_fasta_percent_label(value) if fraction_metric else _custom_fasta_count_label(value, fraction) for value, fraction in zip(raw_values, total_fraction_values)]
            )
            ax.bar(x_values, heights, width=width, label=method)
            _annotate_custom_fasta_bars(ax, x_values, heights, labels)
        ax.set_xticks([index + width * (len(methods) - 1) / 2 for index in range(len(bins))])
        ax.set_xticklabels([str(bin_length) for bin_length in bins], fontsize=12)
        ax.set_xlabel("read bin", fontsize=14)
        if fraction_metric:
            ax.set_ylabel(f"{ylabel} (%)", fontsize=14)
        else:
            ax.set_ylabel(f"{ylabel} out of {input_reads_total:,} input reads" if input_reads_total else ylabel, fontsize=14)
        if fraction_metric:
            ax.set_ylim(0.0, 100.0)
        else:
            _pad_y_axis_for_value_labels(ax)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=12, frameon=False)
        title_suffix = f" ({input_reads_total:,} input reads)" if input_reads_total else ""
        ax.set_title(f"{dataset_label}: {ylabel}{title_suffix}", fontsize=14)
        fig.tight_layout()
        _save_fast_paper_figure(fig, output)
        plt.close(fig)
        outputs[output.stem] = output
    return outputs


def _custom_fasta_plot_metadata(output_dir: Path) -> dict[str, Any]:
    metadata_path = output_dir / "run_metadata.json"
    if not metadata_path.exists():
        return {}
    try:
        with open(metadata_path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError):
        return {}


def _custom_fasta_total_reads(rows: list[dict[str, str]], metadata: dict[str, Any]) -> int:
    try:
        return int(metadata.get("input_reads_total") or 0)
    except (TypeError, ValueError):
        pass
    for row in rows:
        try:
            return int(row.get("input_reads_total", 0) or 0)
        except (TypeError, ValueError):
            continue
    return 0


def _custom_fasta_dataset_label(metadata: dict[str, Any]) -> str:
    dataset = str(metadata.get("dataset") or "custom_fasta")
    fasta = str(metadata.get("fasta") or "")
    if fasta:
        return f"{Path(fasta).stem} ({dataset})"
    return dataset


def _custom_fasta_percent_label(value: str) -> str:
    if not value:
        return ""
    try:
        percent = Decimal(value) * Decimal("100")
    except (InvalidOperation, ValueError):
        return value
    rendered = format(percent, "f").rstrip("0").rstrip(".")
    return f"{rendered or '0'}%"


def _custom_fasta_count_label(value: str, fraction: str) -> str:
    if not value:
        return ""
    percent = _custom_fasta_percent_label(fraction)
    return f"{value}\n({percent})" if percent else value


def _annotate_custom_fasta_bars(ax: Any, x_values: Iterable[Any], heights: Iterable[float], labels: Iterable[str]) -> None:
    for x_value, height, label in zip(x_values, heights, labels):
        if not label or math.isnan(height):
            continue
        ax.annotate(
            label,
            (x_value, height),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            va="bottom",
            fontsize=6,
            rotation=90,
        )


def _write_fast_hybrid_outputs(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    results_dir: Path,
    policy_suffix: str,
    hybrid_index_variants: str | list[str] | None,
) -> dict[str, str]:
    pred_dir = ensure_dir(results_dir / "predictions")
    outputs: dict[str, str] = {}
    rescue_rows: list[dict[str, Any]] = []
    speed_rows: list[dict[str, Any]] = []
    resolved = resolve_fast_hybrid_index_variants(config, hybrid_index_variants, policy_suffix)
    for ml_config in ml_configs:
        model_name = str(ml_config["model"]["name"])
        for index_variant in resolved:
            method = _fast_hybrid_method_name(index_variant, model_name)
            for dataset in FAST_COMPARISON_DATASETS:
                minimap2_rows = _read_fast_minimap2_hybrid_predictions(config, index_variant, dataset, policy_suffix)
                cnn_rows = _read_fast_cnn_hybrid_predictions(ml_config, dataset, policy_suffix)
                hybrid_rows = build_fast_hybrid_predictions(minimap2_rows, cnn_rows, model_name, index_variant)
                pred_path = _fast_hybrid_prediction_path(results_dir, dataset, method, policy_suffix)
                write_tsv(pred_path, hybrid_rows, HYBRID_PREDICTION_FIELDS)
                outputs[f"{dataset}_{method}_hybrid_predictions{_output_key_suffix(policy_suffix)}"] = str(pred_path)
                rescue_rows.extend(_fast_hybrid_rescue_rows(method, index_variant, model_name, dataset, hybrid_rows))
                speed_rows.append(_fast_hybrid_estimated_speed_row(config, ml_config, method, index_variant, model_name, dataset, hybrid_rows, policy_suffix))
    rescue_path = results_dir / f"hybrid_rescue_summary{_policy_file_suffix(policy_suffix)}.csv"
    speed_path = results_dir / f"hybrid_operational_speed{_policy_file_suffix(policy_suffix)}.csv"
    _write_csv(rescue_path, rescue_rows, FAST_HYBRID_RESCUE_FIELDS)
    _write_csv(speed_path, speed_rows, FAST_HYBRID_SPEED_FIELDS)
    outputs[f"hybrid_rescue{_output_key_suffix(policy_suffix)}"] = str(rescue_path)
    outputs[f"hybrid_speed{_output_key_suffix(policy_suffix)}"] = str(speed_path)
    return outputs


def build_fast_hybrid_predictions(
    minimap2_rows: list[dict[str, str]],
    cnn_rows: list[dict[str, str]],
    cnn_model: str,
    index_variant: str,
) -> list[dict[str, Any]]:
    minimap2_by_key = _unique_fast_hybrid_rows_by_key(minimap2_rows, "minimap2")
    cnn_by_key = _unique_fast_hybrid_rows_by_key(cnn_rows, "CNN")
    missing_cnn = sorted(set(minimap2_by_key) - set(cnn_by_key))
    missing_minimap2 = sorted(set(cnn_by_key) - set(minimap2_by_key))
    if missing_cnn or missing_minimap2:
        examples = missing_cnn[:3] + missing_minimap2[:3]
        rendered = ", ".join("|".join(map(str, key)) for key in examples)
        raise RuntimeError(
            "FAST hybrid prediction inputs do not have matching dataset/read_id/prefix_length keys. "
            f"missing_cnn={len(missing_cnn)} missing_minimap2={len(missing_minimap2)} examples={rendered}"
        )
    method = _fast_hybrid_method_name(index_variant, cnn_model)
    out: list[dict[str, Any]] = []
    for mm_row in minimap2_rows:
        cnn_row = cnn_by_key[_fast_hybrid_key(mm_row)]
        mm_decision = _coerce_int(mm_row.get("decision", 0))
        cnn_decision = _coerce_int(cnn_row.get("decision", 0))
        label = _coerce_int(cnn_row.get("label", 1 if mm_row.get("source_class") == POSITIVE_CLASS else 0))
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
                "cnn_probability": _coerce_float(cnn_row.get("probability", 0.0)),
                "cnn_threshold": _coerce_float(cnn_row.get("threshold", 0.5)),
                "cnn_decision": cnn_decision,
                "decision": 1 if mm_decision == 1 else cnn_decision,
                "rescued_by_cnn": rescued,
                "cnn_rescued_true_positive": int(rescued and label == 1),
                "cnn_rescued_false_positive": int(rescued and label == 0),
            }
        )
    return out


def _fast_hybrid_summary_rows(
    results_dir: Path,
    ml_configs: list[dict[str, Any]],
    policy_suffix: str,
    hybrid_index_variants: str | list[str] | None,
) -> list[dict[str, Any]]:
    speed_by_method = {(row["method"], row["dataset"]): row for row in _fast_hybrid_speed_rows(results_dir, policy_suffix)}
    out: list[dict[str, Any]] = []
    for ml_config in ml_configs:
        model_name = str(ml_config["model"]["name"])
        for index_variant in resolve_fast_hybrid_index_variants_for_outputs(results_dir, model_name, hybrid_index_variants, policy_suffix):
            method = _fast_hybrid_method_name(index_variant, model_name)
            pred_path = _fast_hybrid_prediction_path(results_dir, "wastewater_mixture_fast", method, policy_suffix)
            if not pred_path.exists():
                continue
            speed = speed_by_method.get((method, "wastewater_mixture_fast"), {})
            for row in _metrics_by_prefix(read_tsv(pred_path), "wastewater_mixture_fast"):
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


def resolve_fast_hybrid_index_variants_for_outputs(
    results_dir: Path,
    model_name: str,
    requested: str | list[str] | None,
    policy_suffix: str,
) -> list[str]:
    requested_items = _normalize_hybrid_index_variant_request(requested)
    if requested_items not in (["best_fair"], ["all_fair"]):
        return requested_items
    pred_dir = results_dir / "predictions"
    suffix = _policy_file_suffix(policy_suffix)
    prefix = "wastewater_mixture_fast_hybrid_"
    tail = f"_{model_name}_predictions{suffix}.tsv"
    variants: list[str] = []
    if pred_dir.exists():
        for path in sorted(pred_dir.glob(f"{prefix}*{tail}")):
            variant = path.name[len(prefix) : -len(tail)]
            variants.append(variant)
    return variants


def _fast_hybrid_rescue_rows(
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


def _fast_hybrid_estimated_speed_row(
    config: dict[str, Any],
    ml_config: dict[str, Any],
    method: str,
    index_variant: str,
    cnn_model: str,
    dataset: str,
    rows: list[dict[str, Any]],
    policy_suffix: str,
) -> dict[str, Any]:
    minimap2_speed = _lookup_fast_minimap2_speed(config, index_variant, dataset, policy_suffix)
    cnn_speed = _lookup_fast_cnn_speed(ml_config, dataset)
    minimap2_seconds = _coerce_float(minimap2_speed.get("mapping_seconds", 0.0))
    cnn_seconds = _coerce_float(cnn_speed.get("total_seconds", 0.0))
    num_reads = _coerce_int(minimap2_speed.get("num_reads", len(rows)))
    num_bases = _coerce_int(minimap2_speed.get("num_bases", cnn_speed.get("num_bases", 0)))
    minimap2_negative = sum(1 for row in rows if _coerce_int(row.get("minimap2_decision", 0)) == 0)
    fallback_fraction = minimap2_negative / len(rows) if rows else 0.0
    hybrid_seconds = minimap2_seconds + cnn_seconds * fallback_fraction
    reads_per_second = num_reads / hybrid_seconds if hybrid_seconds > 0 else 0.0
    return {
        "method": method,
        "index_variant": index_variant,
        "cnn_model": cnn_model,
        "dataset": dataset,
        "num_reads": num_reads,
        "num_bases": num_bases,
        "minimap2_mapping_seconds": f"{minimap2_seconds:.6f}",
        "cnn_total_seconds": f"{cnn_seconds:.6f}",
        "minimap2_negative_fraction": f"{fallback_fraction:.6f}",
        "hybrid_total_seconds": f"{hybrid_seconds:.6f}",
        "reads_per_second": f"{reads_per_second:.3f}",
        "estimated_ms_per_read": f"{(1000.0 / reads_per_second) if reads_per_second else 0.0:.6f}",
        "speed_source": "estimated_minimap2_plus_weighted_cnn",
    }


def _fast_hybrid_speed_rows(results_dir: Path, policy_suffix: str) -> list[dict[str, str]]:
    true_path = results_dir / f"hybrid_true_operational_speed{_policy_file_suffix(policy_suffix)}.csv"
    if true_path.exists():
        return _read_csv(true_path)
    estimated_path = results_dir / f"hybrid_operational_speed{_policy_file_suffix(policy_suffix)}.csv"
    if estimated_path.exists():
        return _read_csv(estimated_path)
    return []


def _read_fast_minimap2_hybrid_predictions(config: dict[str, Any], index_variant: str, dataset: str, policy_suffix: str) -> list[dict[str, str]]:
    path = Path(config["paths"]["results_dir"]) / "predictions" / f"{index_variant}_{dataset}_predictions{_policy_file_suffix(policy_suffix)}.tsv"
    if not path.exists():
        raise RuntimeError(f"Missing FAST minimap2 predictions for hybrid: {path}. Run script 51 first.")
    return read_tsv(path)


def _read_fast_cnn_hybrid_predictions(ml_config: dict[str, Any], dataset: str, policy_suffix: str) -> list[dict[str, str]]:
    model_name = str(ml_config["model"]["name"])
    path = Path(ml_config["outputs"]["root"]) / "predictions" / f"{dataset}_{model_name}_predictions{_ml_policy_file_suffix(policy_suffix)}.tsv"
    if not path.exists():
        raise RuntimeError(f"Missing FAST CNN predictions for hybrid: {path}. Run script 56 without --reuse-ml-predictions first.")
    return read_tsv(path)


def _lookup_fast_minimap2_speed(config: dict[str, Any], index_variant: str, dataset: str, policy_suffix: str) -> dict[str, str]:
    path = Path(config["paths"]["results_dir"]) / f"minimap2_operational_speed{_policy_file_suffix(policy_suffix)}.csv"
    if not path.exists():
        raise RuntimeError(f"Missing FAST minimap2 speed table for hybrid: {path}. Run script 51 first.")
    for row in _read_csv(path):
        if row.get("index_variant") == index_variant and row.get("dataset") == dataset:
            return row
    raise RuntimeError(f"No FAST minimap2 speed row found for index_variant={index_variant} dataset={dataset} in {path}")


def _lookup_fast_cnn_speed(ml_config: dict[str, Any], dataset: str) -> dict[str, str]:
    model_name = str(ml_config["model"]["name"])
    path = Path(ml_config["outputs"]["root"]) / "metrics" / f"{model_name}_speed.csv"
    if not path.exists():
        raise RuntimeError(f"Missing FAST CNN speed table for hybrid: {path}. Run script 56 without --reuse-ml-predictions first.")
    for row in _read_csv(path):
        if row.get("dataset") == dataset:
            return row
    raise RuntimeError(f"No FAST CNN speed row found for model={model_name} dataset={dataset} in {path}")


def _unique_fast_hybrid_rows_by_key(rows: list[dict[str, str]], source: str) -> dict[tuple[str, str, int], dict[str, str]]:
    out: dict[tuple[str, str, int], dict[str, str]] = {}
    duplicates: list[tuple[str, str, int]] = []
    for row in rows:
        key = _fast_hybrid_key(row)
        if key in out:
            duplicates.append(key)
        out[key] = row
    if duplicates:
        examples = ", ".join("|".join(map(str, key)) for key in duplicates[:5])
        raise RuntimeError(f"Duplicate FAST {source} prediction keys for hybrid join: {examples}")
    return out


def _fast_hybrid_key(row: dict[str, Any]) -> tuple[str, str, int]:
    return (str(row.get("dataset", "")), str(row.get("read_id", "")), _coerce_int(row.get("prefix_length", 0)))


def _fast_hybrid_method_name(index_variant: str, cnn_model: str) -> str:
    return f"hybrid_{index_variant}_{cnn_model}"


def _fast_hybrid_prediction_path(results_dir: Path, dataset: str, method: str, policy_suffix: str) -> Path:
    return results_dir / "predictions" / f"{dataset}_{method}_predictions{_policy_file_suffix(policy_suffix)}.tsv"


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


def benchmark_checkv_fast_hybrid_latency(
    minimap2_config: dict[str, Any],
    ml_config: dict[str, Any],
    checkpoint: str | Path,
    dataset: str,
    prefix_lengths: list[int],
    batch_sizes: list[int],
    streaming_loads: list[float],
    max_batch_wait_ms_values: list[float],
    output: str | Path,
    *,
    hybrid_index_variants: str | list[str] | None = "best_fair",
    device: str | None = None,
    max_reads_per_prefix: int = 2048,
    warmup_batches: int = 2,
    expected_live_rate_rps: float = 1000.0,
    streaming_simulation_seconds: float = 10.0,
    streaming_max_batch_size: int = 32,
    force: bool = False,
    plot: bool = False,
) -> dict[str, str]:
    output_path = Path(output)
    if output_path.exists() and not force:
        raise RuntimeError(f"Refusing to overwrite existing hybrid latency CSV: {output_path}. Use --force to replace it.")
    require_tools(minimap2_config, ["minimap2"])
    model_name = str(ml_config["model"]["name"])
    ml_config_path = str(ml_config.get("_config_path", ""))
    selected_by_policy = _load_selected_params_by_policy(minimap2_config, Path(minimap2_config["paths"]["results_dir"]))
    selected_default = selected_by_policy.get("", {})
    specs = {spec["index_variant"]: spec for spec in minimap2_fast_index_specs(minimap2_config, validation=False)}
    resolved = resolve_fast_hybrid_index_variants(minimap2_config, hybrid_index_variants, "")
    truth_path = Path(minimap2_config["paths"]["reads_dir"]) / f"{dataset}_truth.csv"
    if not truth_path.exists():
        raise RuntimeError(f"Missing hybrid latency truth file: {truth_path}")
    truth_rows = _read_csv(truth_path)
    all_rows: list[dict[str, Any]] = []
    true_speed_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="checkv_fast_hybrid_latency_") as tmp:
        tmp_dir = Path(tmp)
        for index_variant in resolved:
            if index_variant not in specs:
                raise RuntimeError(f"Unknown hybrid minimap2 index variant: {index_variant}")
            if index_variant not in selected_default:
                raise RuntimeError(f"No selected minimap2 params found for hybrid index variant: {index_variant}")
            spec = specs[index_variant]
            params = selected_default[index_variant]
            k, w, mapq = int(params["k"]), int(params["w"]), int(params["mapq_threshold"])
            source_fasta = Path(minimap2_config["paths"]["index_fasta_dir"]) / spec["fasta_name"]
            index_path = Path(minimap2_config["paths"]["index_dir"]) / f"{index_variant}_k{k}_w{w}.mmi"
            if not index_path.exists():
                build_index(minimap2_config["tools"].get("minimap2", "minimap2"), source_fasta, index_path, preset=spec["preset"], k=k, w=w)
            method = _fast_hybrid_method_name(index_variant, model_name)
            label = method
            per_prefix_info: dict[int, dict[str, Any]] = {}
            fallback_rows: list[dict[str, Any]] = []
            for prefix in prefix_lengths:
                selected_rows = _hybrid_latency_rows_for_prefix(truth_rows, int(prefix), max_reads_per_prefix)
                if not selected_rows:
                    print(f"[hybrid-latency] WARNING: no rows for prefix {prefix} in {dataset}", flush=True)
                    continue
                fasta_path = tmp_dir / f"{index_variant}_{dataset}_{prefix}.fa"
                paf_path = tmp_dir / f"{index_variant}_{dataset}_{prefix}.paf"
                write_fasta(fasta_path, [(str(row["read_id"]), str(row["sequence"])) for row in selected_rows])
                seconds = run_mapping(
                    minimap2_config["tools"].get("minimap2", "minimap2"),
                    spec["preset"],
                    int(minimap2_config["minimap2"]["threads"]),
                    index_path,
                    fasta_path,
                    paf_path,
                )
                predictions = _prediction_rows(selected_rows, parse_paf_best(paf_path), index_variant, k, w, mapq)
                prediction_by_read = {row["read_id"]: row for row in predictions}
                fallback_for_prefix = [row for row in selected_rows if _coerce_int(prediction_by_read.get(row["read_id"], {}).get("decision", 0)) == 0]
                fallback_rows.extend(fallback_for_prefix)
                per_prefix_info[int(prefix)] = {
                    "selected_rows": selected_rows,
                    "predictions": predictions,
                    "fallback_rows": fallback_for_prefix,
                    "fallback_flags": [_coerce_int(prediction_by_read.get(row["read_id"], {}).get("decision", 0)) == 0 for row in selected_rows],
                    "mapping_seconds": seconds,
                    "num_reads": len(selected_rows),
                    "num_bases": sum(len(str(row.get("sequence", ""))) for row in selected_rows),
                    "index_variant": index_variant,
                    "cnn_model": model_name,
                    "method": method,
                }
                print(
                    f"[hybrid-latency] {label} prefix={prefix}: minimap2 negatives "
                    f"{len(fallback_for_prefix)}/{len(selected_rows)}",
                    flush=True,
                )
            cnn_micro_rows: list[dict[str, Any]] = []
            if fallback_rows:
                cnn_micro_rows = _microbenchmark_model(
                    ml_config,
                    checkpoint,
                    label,
                    ml_config_path,
                    dataset,
                    prefix_lengths,
                    batch_sizes,
                    device=device,
                    max_reads_per_prefix=max_reads_per_prefix,
                    warmup_batches=warmup_batches,
                    rows_override=fallback_rows,
                    cycle_to_max_reads=False,
                )
            combined_micro = _combined_hybrid_micro_rows(
                per_prefix_info,
                cnn_micro_rows,
                label,
                ml_config_path,
                str(checkpoint),
                dataset,
                batch_sizes,
            )
            all_rows.extend(combined_micro)
            all_rows.extend(
                _hybrid_streaming_rows(
                    per_prefix_info,
                    cnn_micro_rows,
                    combined_micro,
                    label,
                    ml_config_path,
                    str(checkpoint),
                    dataset,
                    streaming_loads,
                    max_batch_wait_ms_values,
                    expected_live_rate_rps,
                    streaming_simulation_seconds,
                    streaming_max_batch_size,
                    _best_validation_recall_mean(ml_config),
                )
            )
            true_speed_rows.append(_hybrid_true_speed_row(method, index_variant, model_name, dataset, combined_micro))
    _write_latency_csv(output_path, all_rows, LATENCY_BENCHMARK_FIELDS)
    comparison_dir = ensure_dir(Path(minimap2_config.get("comparison", {}).get("results_dir", output_path.parent)))
    true_speed_path = comparison_dir / "hybrid_true_operational_speed.csv"
    _write_csv(true_speed_path, true_speed_rows, FAST_HYBRID_SPEED_FIELDS)
    outputs = {"latency_benchmark": str(output_path), "hybrid_true_speed": str(true_speed_path)}
    if plot:
        outputs.update(_plot_latency_outputs(output_path))
    return outputs


def _hybrid_latency_rows_for_prefix(rows: list[dict[str, Any]], prefix: int, max_reads: int) -> list[dict[str, Any]]:
    exact = [row for row in rows if _coerce_int(row.get("prefix_length")) == prefix and len(str(row.get("sequence", ""))) >= prefix]
    selected = exact[:max_reads]
    return [{**row, "prefix_length": prefix, "sequence": str(row.get("sequence", ""))[:prefix]} for row in selected]


def _combined_hybrid_micro_rows(
    per_prefix_info: dict[int, dict[str, Any]],
    cnn_micro_rows: list[dict[str, Any]],
    label: str,
    config_path: str,
    checkpoint: str,
    dataset: str,
    batch_sizes: list[int],
) -> list[dict[str, Any]]:
    cnn_by_prefix_batch = {
        (int(row["prefix_length"]), int(row["batch_size"])): row
        for row in cnn_micro_rows
        if row.get("batch_size") != ""
    }
    exemplar = next((row for row in cnn_micro_rows if row.get("mode") == "micro"), {})
    out: list[dict[str, Any]] = []
    for prefix, info in sorted(per_prefix_info.items()):
        for batch_size in batch_sizes:
            cnn = cnn_by_prefix_batch.get((prefix, int(batch_size)), {})
            num_reads = int(info["num_reads"])
            num_bases = int(info["num_bases"])
            minimap2_seconds = float(info["mapping_seconds"])
            cnn_total_seconds = _latency_float(cnn.get("total_seconds"))
            total_seconds = minimap2_seconds + cnn_total_seconds
            reads_per_second = num_reads / total_seconds if total_seconds > 0 else 0.0
            num_batches = _coerce_int(cnn.get("num_batches", 0))
            out.append(
                {
                    "mode": "micro",
                    "model": label,
                    "config": config_path,
                    "checkpoint": checkpoint,
                    "dataset": dataset,
                    "prefix_length": prefix,
                    "batch_size": batch_size,
                    "streaming_load_rps": "",
                    "expected_live_rate_rps": "",
                    "load_multiplier": "",
                    "max_batch_wait_ms": "",
                    "streaming_max_batch_size": "",
                    "simulation_seconds": "",
                    "num_reads": num_reads,
                    "num_batches": num_batches,
                    "num_bases": num_bases,
                    "device": cnn.get("device", exemplar.get("device", "cpu")),
                    "measured_gpu_name": cnn.get("measured_gpu_name", exemplar.get("measured_gpu_name", "")),
                    "gpu_memory_total_gb": cnn.get("gpu_memory_total_gb", exemplar.get("gpu_memory_total_gb", "")),
                    "torch_dtype_used": cnn.get("torch_dtype_used", exemplar.get("torch_dtype_used", "")),
                    "dtype_was_downcast": cnn.get("dtype_was_downcast", exemplar.get("dtype_was_downcast", "")),
                    "feature_extraction_seconds": cnn.get("feature_extraction_seconds", "0.000000"),
                    "model_forward_seconds": cnn.get("model_forward_seconds", "0.000000"),
                    "total_seconds": f"{total_seconds:.6f}",
                    "feature_extraction_ms_per_read": f"{(_latency_float(cnn.get('feature_extraction_seconds')) * 1000.0 / num_reads) if num_reads else 0.0:.6f}",
                    "model_forward_ms_per_read": f"{(_latency_float(cnn.get('model_forward_seconds')) * 1000.0 / num_reads) if num_reads else 0.0:.6f}",
                    "gpu_inference_ms": f"{(_latency_float(cnn.get('model_forward_seconds')) * 1000.0 / num_reads) if num_reads else 0.0:.6f}",
                    "dna_branch_forward_ms_per_read": cnn.get("dna_branch_forward_ms_per_read", ""),
                    "protein_branch_forward_ms_per_read": cnn.get("protein_branch_forward_ms_per_read", ""),
                    "fusion_head_forward_ms_per_read": cnn.get("fusion_head_forward_ms_per_read", ""),
                    "end_to_end_ms_incl_preprocessing": f"{(total_seconds * 1000.0 / num_reads) if num_reads else 0.0:.6f}",
                    "batch_wait_ms_per_read": "",
                    "total_decision_ms_per_read": f"{(total_seconds * 1000.0 / num_reads) if num_reads else 0.0:.6f}",
                    "batch_processing_ms": f"{(total_seconds * 1000.0 / max(1, num_batches)) if num_batches else (total_seconds * 1000.0):.6f}",
                    "reads_per_second": f"{reads_per_second:.3f}",
                    "bases_per_second": f"{(num_bases / total_seconds) if total_seconds else 0.0:.3f}",
                    "p50_decision_latency_ms": "",
                    "p95_decision_latency_ms": "",
                    "p99_decision_latency_ms": "",
                    "max_queue_depth": "",
                    "queue_growth_reads": "",
                    "gpu_memory_gb": cnn.get("gpu_memory_gb", exemplar.get("gpu_memory_gb", "0.000000")),
                    "cuda_oom": _coerce_int(cnn.get("cuda_oom", 0)),
                    "max_feasible_batch_size": cnn.get("max_feasible_batch_size", batch_size),
                    "effective_streaming_max_batch_size": "",
                    "effective_model_input_length": min(prefix, _coerce_int(cnn.get("effective_model_input_length", prefix), prefix)),
                    "passes_latency_100_200": "",
                    "passes_stable_queue": "",
                    "passes_2x_expected_throughput": "",
                    "adaptive_ready_at_2x": "",
                    "validation_recall_mean": "",
                }
            )
    return out


def _hybrid_streaming_rows(
    per_prefix_info: dict[int, dict[str, Any]],
    cnn_micro_rows: list[dict[str, Any]],
    combined_micro_rows: list[dict[str, Any]],
    label: str,
    config_path: str,
    checkpoint: str,
    dataset: str,
    streaming_loads: list[float],
    max_batch_wait_ms_values: list[float],
    expected_live_rate_rps: float,
    simulation_seconds: float,
    streaming_max_batch_size: int,
    validation_recall_mean: float | None,
) -> list[dict[str, Any]]:
    cnn_timing: dict[int, dict[int, dict[str, float]]] = defaultdict(dict)
    for row in cnn_micro_rows:
        if row.get("batch_size") == "" or _coerce_int(row.get("cuda_oom", 0)) > 0:
            continue
        prefix = _coerce_int(row.get("prefix_length"))
        batches = max(1, _coerce_int(row.get("num_batches"), 1))
        cnn_timing[prefix][_coerce_int(row.get("batch_size"))] = {
            "feature_batch_ms": _latency_float(row.get("feature_extraction_seconds")) * 1000.0 / batches,
            "forward_batch_ms": _latency_float(row.get("model_forward_seconds")) * 1000.0 / batches,
            "batch_processing_ms": _latency_float(row.get("batch_processing_ms")),
        }
    combined_by_prefix = {int(row["prefix_length"]): row for row in combined_micro_rows if row.get("mode") == "micro"}
    out: list[dict[str, Any]] = []
    for prefix, info in sorted(per_prefix_info.items()):
        representative = combined_by_prefix.get(prefix, {})
        for load in streaming_loads:
            for wait_ms in max_batch_wait_ms_values:
                out.append(
                    _simulate_fast_hybrid_streaming_latency(
                        label=label,
                        config_path=config_path,
                        checkpoint=checkpoint,
                        dataset=dataset,
                        prefix=prefix,
                        load_rps=float(load),
                        expected_live_rate_rps=expected_live_rate_rps,
                        max_batch_wait_ms=float(wait_ms),
                        streaming_max_batch_size=streaming_max_batch_size,
                        simulation_seconds=simulation_seconds,
                        minimap2_seconds=float(info["mapping_seconds"]),
                        measured_num_reads=int(info["num_reads"]),
                        num_bases_per_read=float(info["num_bases"]) / max(1.0, float(info["num_reads"])),
                        fallback_flags=list(info["fallback_flags"]),
                        cnn_timing_by_batch_size=cnn_timing.get(prefix, {}),
                        representative=representative,
                        validation_recall_mean=validation_recall_mean,
                    )
                )
    return out


def _simulate_fast_hybrid_streaming_latency(
    *,
    label: str,
    config_path: str,
    checkpoint: str,
    dataset: str,
    prefix: int,
    load_rps: float,
    expected_live_rate_rps: float,
    max_batch_wait_ms: float,
    streaming_max_batch_size: int,
    simulation_seconds: float,
    minimap2_seconds: float,
    measured_num_reads: int,
    num_bases_per_read: float,
    fallback_flags: list[bool],
    cnn_timing_by_batch_size: dict[int, dict[str, float]],
    representative: dict[str, Any],
    validation_recall_mean: float | None,
) -> dict[str, Any]:
    num_reads = max(1, int(round(load_rps * simulation_seconds)))
    arrivals = [index / load_rps for index in range(num_reads)]
    mm_service_s = minimap2_seconds / max(1, measured_num_reads)
    mm_available = 0.0
    fallback_arrivals: list[tuple[float, float]] = []
    latencies_ms: list[float] = []
    for index, arrival in enumerate(arrivals):
        start = max(arrival, mm_available)
        mm_done = start + mm_service_s
        mm_available = mm_done
        is_fallback = fallback_flags[index % len(fallback_flags)] if fallback_flags else False
        if is_fallback:
            fallback_arrivals.append((mm_done, arrival))
        else:
            latencies_ms.append((mm_done - arrival) * 1000.0)
    cnn_available = 0.0
    read_index = 0
    wait_s = max_batch_wait_ms / 1000.0
    feature_ms_total = 0.0
    forward_ms_total = 0.0
    processing_ms_total = 0.0
    wait_ms_values: list[float] = []
    max_queue_depth = 0
    batch_count = 0
    while read_index < len(fallback_arrivals):
        first_arrival = fallback_arrivals[read_index][0]
        deadline = first_arrival + wait_s
        end_index = read_index + 1
        while end_index < len(fallback_arrivals) and end_index - read_index < streaming_max_batch_size and fallback_arrivals[end_index][0] <= deadline:
            end_index += 1
        full_batch = end_index - read_index >= streaming_max_batch_size
        batch_release = fallback_arrivals[end_index - 1][0] if full_batch else deadline
        start_time = max(cnn_available, batch_release)
        batch_size = end_index - read_index
        timing = _hybrid_timing_for_batch_size(cnn_timing_by_batch_size, batch_size)
        processing_seconds = timing["batch_processing_ms"] / 1000.0
        complete = start_time + processing_seconds
        arrived_by_start = sum(1 for fallback_arrival, _original in fallback_arrivals if fallback_arrival <= start_time)
        max_queue_depth = max(max_queue_depth, max(0, arrived_by_start - read_index))
        feature_ms_total += timing["feature_batch_ms"]
        forward_ms_total += timing["forward_batch_ms"]
        processing_ms_total += timing["batch_processing_ms"]
        batch_count += 1
        for fallback_arrival, original_arrival in fallback_arrivals[read_index:end_index]:
            wait_ms_values.append(max(0.0, (start_time - fallback_arrival) * 1000.0))
            latencies_ms.append((complete - original_arrival) * 1000.0)
        read_index = end_index
        cnn_available = complete
    finish_time = max(mm_available, cnn_available)
    sustained_rps = num_reads / finish_time if finish_time > 0 else 0.0
    queue_growth_reads = max(0, int(math.ceil(max(0.0, finish_time - simulation_seconds) * load_rps)))
    p95 = _percentile(latencies_ms, 95)
    p99 = _percentile(latencies_ms, 99)
    load_multiplier = load_rps / expected_live_rate_rps if expected_live_rate_rps else 0.0
    passes_latency = p95 <= 100.0 and p99 <= 200.0
    passes_stable = queue_growth_reads == 0
    passes_throughput_2x = sustained_rps >= expected_live_rate_rps * 2.0
    return {
        "mode": "streaming",
        "model": label,
        "config": config_path,
        "checkpoint": checkpoint,
        "dataset": dataset,
        "prefix_length": prefix,
        "batch_size": "",
        "streaming_load_rps": f"{load_rps:.3f}",
        "expected_live_rate_rps": f"{expected_live_rate_rps:.3f}",
        "load_multiplier": f"{load_multiplier:.3f}",
        "max_batch_wait_ms": f"{max_batch_wait_ms:.3f}",
        "streaming_max_batch_size": streaming_max_batch_size,
        "simulation_seconds": f"{simulation_seconds:.3f}",
        "num_reads": num_reads,
        "num_batches": batch_count,
        "num_bases": int(round(num_bases_per_read * num_reads)),
        "device": representative.get("device", "cpu"),
        "measured_gpu_name": representative.get("measured_gpu_name", ""),
        "gpu_memory_total_gb": representative.get("gpu_memory_total_gb", ""),
        "torch_dtype_used": representative.get("torch_dtype_used", ""),
        "dtype_was_downcast": representative.get("dtype_was_downcast", ""),
        "feature_extraction_seconds": f"{feature_ms_total / 1000.0:.6f}",
        "model_forward_seconds": f"{forward_ms_total / 1000.0:.6f}",
        "total_seconds": f"{finish_time:.6f}",
        "feature_extraction_ms_per_read": f"{feature_ms_total / num_reads:.6f}",
        "model_forward_ms_per_read": f"{forward_ms_total / num_reads:.6f}",
        "gpu_inference_ms": f"{forward_ms_total / num_reads:.6f}",
        "dna_branch_forward_ms_per_read": "",
        "protein_branch_forward_ms_per_read": "",
        "fusion_head_forward_ms_per_read": "",
        "end_to_end_ms_incl_preprocessing": f"{(sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0.0:.6f}",
        "batch_wait_ms_per_read": f"{(sum(wait_ms_values) / len(wait_ms_values)) if wait_ms_values else 0.0:.6f}",
        "total_decision_ms_per_read": f"{(sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0.0:.6f}",
        "batch_processing_ms": f"{(processing_ms_total / batch_count) if batch_count else (mm_service_s * 1000.0):.6f}",
        "reads_per_second": f"{sustained_rps:.3f}",
        "bases_per_second": f"{(num_bases_per_read * num_reads / finish_time) if finish_time > 0 else 0.0:.3f}",
        "p50_decision_latency_ms": f"{_percentile(latencies_ms, 50):.6f}",
        "p95_decision_latency_ms": f"{p95:.6f}",
        "p99_decision_latency_ms": f"{p99:.6f}",
        "max_queue_depth": max_queue_depth,
        "queue_growth_reads": queue_growth_reads,
        "gpu_memory_gb": representative.get("gpu_memory_gb", "0.000000"),
        "cuda_oom": representative.get("cuda_oom", 0),
        "max_feasible_batch_size": representative.get("max_feasible_batch_size", 0),
        "effective_streaming_max_batch_size": min(streaming_max_batch_size, _coerce_int(representative.get("max_feasible_batch_size", streaming_max_batch_size), streaming_max_batch_size)),
        "effective_model_input_length": representative.get("effective_model_input_length", prefix),
        "passes_latency_100_200": int(passes_latency),
        "passes_stable_queue": int(passes_stable),
        "passes_2x_expected_throughput": int(passes_throughput_2x),
        "adaptive_ready_at_2x": int(load_multiplier >= 2.0 and passes_latency and passes_stable and passes_throughput_2x),
        "validation_recall_mean": "" if validation_recall_mean is None else f"{validation_recall_mean:.6f}",
    }


def _hybrid_timing_for_batch_size(timing_by_batch_size: dict[int, dict[str, float]], batch_size: int) -> dict[str, float]:
    if not timing_by_batch_size:
        return {"feature_batch_ms": 0.0, "forward_batch_ms": 0.0, "batch_processing_ms": 0.0}
    if batch_size in timing_by_batch_size:
        return timing_by_batch_size[batch_size]
    larger = sorted(size for size in timing_by_batch_size if size >= batch_size)
    if larger:
        return timing_by_batch_size[larger[0]]
    largest = max(timing_by_batch_size)
    base = timing_by_batch_size[largest]
    scale = batch_size / largest
    return {key: value * scale for key, value in base.items()}


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * (q / 100.0)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _hybrid_true_speed_row(method: str, index_variant: str, model_name: str, dataset: str, combined_micro_rows: list[dict[str, Any]]) -> dict[str, Any]:
    best_by_prefix: dict[int, dict[str, Any]] = {}
    for row in combined_micro_rows:
        prefix = _coerce_int(row.get("prefix_length"))
        current = best_by_prefix.get(prefix)
        if current is None or _latency_float(row.get("reads_per_second")) > _latency_float(current.get("reads_per_second")):
            best_by_prefix[prefix] = row
    best_rows = list(best_by_prefix.values())
    num_reads = sum(_coerce_int(row.get("num_reads")) for row in best_rows)
    num_bases = sum(_coerce_int(row.get("num_bases")) for row in best_rows)
    hybrid_seconds = sum(_latency_float(row.get("total_seconds")) for row in best_rows)
    cnn_seconds = sum(_latency_float(row.get("feature_extraction_seconds")) + _latency_float(row.get("model_forward_seconds")) for row in best_rows)
    minimap2_seconds = max(0.0, hybrid_seconds - cnn_seconds)
    reads_per_second = num_reads / hybrid_seconds if hybrid_seconds else 0.0
    return {
        "method": method,
        "index_variant": index_variant,
        "cnn_model": model_name,
        "dataset": dataset,
        "num_reads": num_reads,
        "num_bases": num_bases,
        "minimap2_mapping_seconds": f"{minimap2_seconds:.6f}",
        "cnn_total_seconds": f"{cnn_seconds:.6f}",
        "minimap2_negative_fraction": "",
        "hybrid_total_seconds": f"{hybrid_seconds:.6f}",
        "reads_per_second": f"{reads_per_second:.3f}",
        "estimated_ms_per_read": f"{(1000.0 / reads_per_second) if reads_per_second else 0.0:.6f}",
        "speed_source": "true_sequential_prefix_benchmark",
    }


def _plot_fast_comparison(
    results_dir: Path,
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    *,
    include_hybrid: bool = False,
    hybrid_index_variants: str | list[str] | None = None,
    paper_prefix_lengths: str | list[int] | None = None,
) -> dict[str, str]:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for plotting.") from exc
    fig_dir = ensure_dir(results_dir / "figures")
    outputs: dict[str, str] = {}
    for suffix, _min_rejection in _fast_comparison_policy_specs(config, ml_configs):
        suffix_part = _policy_file_suffix(suffix)
        outputs[f"fig1{_output_key_suffix(suffix)}"] = str(
            _plot_fast_viral_recall(
                config,
                ml_configs,
                fig_dir / f"fig1_viral_recall_by_ani_with_cnn{suffix_part}.png",
                plt,
                suffix,
                hybrid_results_dir=results_dir,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
            )
        )
        outputs[f"fig1b{_output_key_suffix(suffix)}"] = str(
            _plot_fast_viral_recall_bars(
                config,
                ml_configs,
                fig_dir / f"fig1b_viral_recall_by_ani_with_cnn_bars{suffix_part}.png",
                plt,
                suffix,
                hybrid_results_dir=results_dir,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
            )
        )
        outputs[f"fig1g{_output_key_suffix(suffix)}"] = str(
            _plot_fast_viral_recall_with_all_ani_mean(
                config,
                ml_configs,
                fig_dir / f"fig1g_viral_recall_by_ani_with_all_ani_mean{suffix_part}.png",
                plt,
                suffix,
                hybrid_results_dir=results_dir,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
            )
        )
        outputs[f"fig1h{_output_key_suffix(suffix)}"] = str(
            _plot_fast_viral_recall_with_all_ani_mean(
                config,
                ml_configs,
                fig_dir / f"fig1h_viral_recall_by_ani_with_all_ani_mean_selected_prefixes{suffix_part}.png",
                plt,
                suffix,
                paper_prefix_lengths,
                hybrid_results_dir=results_dir,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
            )
        )
        outputs[f"fig1i{_output_key_suffix(suffix)}"] = str(
            _plot_fast_viral_recall_with_ani_auc(
                config,
                ml_configs,
                fig_dir / f"fig1i_viral_recall_by_ani_with_auc_selected_prefixes{suffix_part}.png",
                plt,
                suffix,
                paper_prefix_lengths,
                hybrid_results_dir=results_dir,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
            )
        )
        outputs[f"fig1j{_output_key_suffix(suffix)}"] = str(
            _plot_fast_viral_recall_with_ani_auc(
                config,
                ml_configs,
                fig_dir / f"fig1j_viral_recall_by_ani_with_auc_selected_prefixes_minimal{suffix_part}.png",
                plt,
                suffix,
                paper_prefix_lengths,
                hybrid_results_dir=results_dir,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
                minimal_style=True,
            )
        )
        outputs[f"fig1c{_output_key_suffix(suffix)}"] = str(
            _plot_fast_viral_recall_heatmap(
                config,
                ml_configs,
                fig_dir / f"fig1c_viral_recall_by_ani_with_cnn_heatmap{suffix_part}.png",
                plt,
                suffix,
                hybrid_results_dir=results_dir,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
            )
        )
        outputs[f"fig1d{_output_key_suffix(suffix)}"] = str(
            _plot_fast_viral_recall_readbouncer_heatmap(
                config,
                ml_configs,
                fig_dir / f"fig1d_viral_recall_by_ani_with_readbouncer_heatmap_selected_prefixes{suffix_part}.png",
                plt,
                suffix,
                paper_prefix_lengths,
                hybrid_results_dir=results_dir,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
            )
        )
        outputs[f"fig1d_no_readbouncer{_output_key_suffix(suffix)}"] = str(
            _plot_fast_viral_recall_heatmap(
                config,
                ml_configs,
                fig_dir / f"fig1d_viral_recall_by_ani_heatmap_selected_prefixes_no_readbouncer{suffix_part}.png",
                plt,
                suffix,
                paper_prefix_lengths,
                hybrid_results_dir=results_dir,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
                include_readbouncer_placeholder=False,
                read_lengths_on_x=True,
                paper_style=True,
                save_svg=True,
            )
        )
        outputs[f"fig1e{_output_key_suffix(suffix)}"] = str(
            _plot_fast_viral_recall_readbouncer_lines(
                config,
                ml_configs,
                fig_dir / f"fig1e_viral_recall_by_ani_with_readbouncer_lines_selected_prefixes{suffix_part}.png",
                plt,
                suffix,
                paper_prefix_lengths,
                hybrid_results_dir=results_dir,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
            )
        )
        outputs[f"fig1e_no_readbouncer{_output_key_suffix(suffix)}"] = str(
            _plot_fast_viral_recall_readbouncer_lines(
                config,
                ml_configs,
                fig_dir / f"fig1e_viral_recall_by_ani_lines_selected_prefixes_no_readbouncer{suffix_part}.png",
                plt,
                suffix,
                paper_prefix_lengths,
                hybrid_results_dir=results_dir,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
                include_readbouncer_placeholder=False,
            )
        )
        outputs[f"fig1f{_output_key_suffix(suffix)}"] = str(
            _plot_fast_viral_recall_readbouncer_lines(
                config,
                ml_configs,
                fig_dir / f"fig1f_viral_recall_by_ani_with_readbouncer_lines_selected_prefixes_no_values{suffix_part}.png",
                plt,
                suffix,
                paper_prefix_lengths,
                hybrid_results_dir=results_dir,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
                annotate_values=False,
            )
        )
        outputs[f"fig1f_no_readbouncer{_output_key_suffix(suffix)}"] = str(
            _plot_fast_viral_recall_readbouncer_lines(
                config,
                ml_configs,
                fig_dir / f"fig1f_viral_recall_by_ani_lines_selected_prefixes_no_values_no_readbouncer{suffix_part}.png",
                plt,
                suffix,
                paper_prefix_lengths,
                hybrid_results_dir=results_dir,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
                annotate_values=False,
                include_readbouncer_placeholder=False,
            )
        )
        outputs[f"fig2{_output_key_suffix(suffix)}"] = str(
            _plot_fast_background(
                config,
                ml_configs,
                fig_dir / f"fig2_background_rejection_with_cnn{suffix_part}.png",
                plt,
                suffix,
                hybrid_results_dir=results_dir,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
            )
        )
        outputs[f"fig2b{_output_key_suffix(suffix)}"] = str(
            _plot_fast_background_heatmap(
                config,
                ml_configs,
                fig_dir / f"fig2b_background_rejection_heatmap_selected_prefixes{suffix_part}.png",
                plt,
                suffix,
                paper_prefix_lengths,
                hybrid_results_dir=results_dir,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
            )
        )
        outputs[f"fig2c{_output_key_suffix(suffix)}"] = str(
            _plot_fast_background_lines_selected_prefixes(
                config,
                ml_configs,
                fig_dir / f"fig2c_background_rejection_lines_selected_prefixes_no_values{suffix_part}.png",
                plt,
                suffix,
                paper_prefix_lengths,
                hybrid_results_dir=results_dir,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
            )
        )
        outputs[f"fig2d{_output_key_suffix(suffix)}"] = str(
            _plot_fast_background_bars_selected_prefixes(
                config,
                ml_configs,
                fig_dir / f"fig2d_background_rejection_bars_selected_prefixes_with_readbouncer{suffix_part}.png",
                plt,
                suffix,
                paper_prefix_lengths,
                hybrid_results_dir=results_dir,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
            )
        )
        outputs[f"fig2d_no_readbouncer{_output_key_suffix(suffix)}"] = str(
            _plot_fast_background_bars_selected_prefixes(
                config,
                ml_configs,
                fig_dir / f"fig2d_background_rejection_bars_selected_prefixes_no_readbouncer{suffix_part}.png",
                plt,
                suffix,
                paper_prefix_lengths,
                hybrid_results_dir=results_dir,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
                include_readbouncer_placeholder=False,
            )
        )
        outputs[f"fig2e{_output_key_suffix(suffix)}"] = str(
            _plot_fast_background_with_all_groups_mean(
                config,
                ml_configs,
                fig_dir / f"fig2e_background_rejection_with_all_groups_mean{suffix_part}.png",
                plt,
                suffix,
                hybrid_results_dir=results_dir,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
            )
        )
        outputs[f"fig2f{_output_key_suffix(suffix)}"] = str(
            _plot_fast_background_with_all_groups_mean(
                config,
                ml_configs,
                fig_dir / f"fig2f_background_rejection_with_all_groups_mean_selected_prefixes{suffix_part}.png",
                plt,
                suffix,
                paper_prefix_lengths,
                hybrid_results_dir=results_dir,
                include_hybrid=include_hybrid,
                hybrid_index_variants=hybrid_index_variants,
            )
        )
        outputs[f"fig3{_output_key_suffix(suffix)}"] = str(_plot_fast_summary(results_dir / f"adaptive_sampling_summary{suffix_part}.csv", fig_dir / f"fig3_wastewater_enrichment_with_cnn{suffix_part}.png", plt))
        if not suffix:
            outputs["fig4"] = str(_plot_fast_speed(config, ml_configs, fig_dir / "fig4_operational_speed_with_cnn.png", plt, hybrid_results_dir=results_dir, include_hybrid=include_hybrid))
    return outputs


def _fast_viral_recall_plot_rows(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    suffix: str,
    *,
    hybrid_results_dir: Path | None = None,
    include_hybrid: bool = False,
    hybrid_index_variants: str | list[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    configured_minimap2 = _configured_fast_index_variants(config)
    mm_path = Path(config["paths"]["results_dir"]) / f"viral_recall_by_ani{_policy_file_suffix(suffix)}.csv"
    if mm_path.exists():
        rows.extend({"method": row["index_variant"], **row} for row in _read_csv(mm_path) if row.get("index_variant") in configured_minimap2)
    for ml_config in ml_configs:
        model_name = str(ml_config["model"]["name"])
        pred_path = Path(ml_config["outputs"]["root"]) / "predictions" / f"viral_test_fast_{model_name}_predictions{_ml_policy_file_suffix(suffix)}.tsv"
        for key, group in _group(read_tsv(pred_path), ["prefix_length", "ani_bin"]).items():
            recall = sum(int(row["decision"]) for row in group) / len(group) if group else 0.0
            rows.append({"method": model_name, "prefix_length": key[0], "ani_bin": key[1], "n": len(group), "viral_recall": f"{recall:.6f}"})
    if include_hybrid and hybrid_results_dir is not None:
        for ml_config in ml_configs:
            model_name = str(ml_config["model"]["name"])
            for index_variant in resolve_fast_hybrid_index_variants_for_outputs(hybrid_results_dir, model_name, hybrid_index_variants, suffix):
                method = _fast_hybrid_method_name(index_variant, model_name)
                pred_path = _fast_hybrid_prediction_path(hybrid_results_dir, "viral_test_fast", method, suffix)
                if not pred_path.exists():
                    continue
                for key, group in _group(read_tsv(pred_path), ["prefix_length", "ani_bin"]).items():
                    recall = sum(int(row["decision"]) for row in group) / len(group) if group else 0.0
                    rows.append({"method": method, "prefix_length": key[0], "ani_bin": key[1], "n": len(group), "viral_recall": f"{recall:.6f}"})
    return rows


def _plot_fast_viral_recall(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    output: Path,
    plt: Any,
    suffix: str,
    *,
    hybrid_results_dir: Path | None = None,
    include_hybrid: bool = False,
    hybrid_index_variants: str | list[str] | None = None,
) -> Path:
    rows = _fast_viral_recall_plot_rows(
        config,
        ml_configs,
        suffix,
        hybrid_results_dir=hybrid_results_dir,
        include_hybrid=include_hybrid,
        hybrid_index_variants=hybrid_index_variants,
    )
    prefixes = sorted({int(row["prefix_length"]) for row in rows})
    fig, axes = plt.subplots(1, max(1, len(prefixes)), figsize=(4.3 * max(1, len(prefixes)), 4), sharey=True, squeeze=False)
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
        ax.set_ylim(0.0, 1.0)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(True, alpha=0.25)
    if prefixes:
        axes[0][0].set_ylabel("viral recall")
        axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def _plot_fast_viral_recall_bars(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    output: Path,
    plt: Any,
    suffix: str,
    *,
    hybrid_results_dir: Path | None = None,
    include_hybrid: bool = False,
    hybrid_index_variants: str | list[str] | None = None,
) -> Path:
    rows = _fast_viral_recall_plot_rows(
        config,
        ml_configs,
        suffix,
        hybrid_results_dir=hybrid_results_dir,
        include_hybrid=include_hybrid,
        hybrid_index_variants=hybrid_index_variants,
    )
    prefixes = sorted({int(row["prefix_length"]) for row in rows})
    if not prefixes:
        fig, ax = plt.subplots(1, 1, figsize=(8, 3))
        ax.text(0.5, 0.5, "No viral recall rows", ha="center", va="center", transform=ax.transAxes)
        fig.tight_layout()
        fig.savefig(output, dpi=220)
        plt.close(fig)
        return output

    fig, axes = plt.subplots(len(prefixes), 1, figsize=(max(8.0, 1.4 * len(prefixes)), 2.8 * len(prefixes)), sharey=True, squeeze=False)
    for ax, prefix in zip(axes[:, 0], prefixes):
        part = [row for row in rows if int(row["prefix_length"]) == prefix]
        bins = sorted({row["ani_bin"] for row in part}, key=_bin_sort_key)
        methods = sorted({row["method"] for row in part})
        width = 0.82 / max(1, len(methods))
        for idx, method in enumerate(methods):
            by_bin = {row["ani_bin"]: row for row in part if row["method"] == method}
            x = [bin_index + idx * width for bin_index in range(len(bins))]
            heights = [float(by_bin[ani_bin]["viral_recall"]) if ani_bin in by_bin else 0.0 for ani_bin in bins]
            ax.bar(x, heights, width=width, label=_fast_comparison_plot_label(method))
            _annotate_bars(ax, x, heights)
        ax.set_title(f"{prefix} bp", loc="left", fontsize=10)
        ax.set_xticks([bin_index + width * (len(methods) - 1) / 2 for bin_index in range(len(bins))])
        ax.set_xticklabels(bins, rotation=25, ha="right")
        ax.set_ylabel("viral recall")
        ax.set_ylim(0.0, 1.12)
        ax.grid(True, axis="y", alpha=0.25)
    axes[-1][0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    axes[-1][0].set_xlabel("ANI bin")
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def _fast_overall_viral_recall(
    rows: list[dict[str, Any]],
    *,
    method: str,
    prefix_length: int,
) -> float:
    matching = [
        row
        for row in rows
        if str(row.get("method", "")) == method and int(row.get("prefix_length", 0) or 0) == prefix_length
    ]
    if not matching:
        return math.nan
    weighted = [
        (float(row["viral_recall"]), float(row["n"]))
        for row in matching
        if str(row.get("n", "")).strip() and float(row.get("n", 0) or 0) > 0
    ]
    if len(weighted) == len(matching):
        total = sum(weight for _value, weight in weighted)
        return sum(value * weight for value, weight in weighted) / total if total else math.nan
    values = [float(row["viral_recall"]) for row in matching]
    return sum(values) / len(values) if values else math.nan


def _fast_ani_bin_midpoint(ani_bin: str) -> float:
    parts = str(ani_bin).split("-", 1)
    if len(parts) != 2:
        return math.nan
    try:
        low = Decimal(parts[0].strip())
        high = Decimal(parts[1].strip())
    except InvalidOperation:
        return math.nan
    return float((low + high) / Decimal("2"))


def _fast_normalized_ani_auc(ani_values: list[tuple[str, float]]) -> float:
    finite_points = [
        (_fast_ani_bin_midpoint(ani_bin), float(value))
        for ani_bin, value in ani_values
        if value is not None and math.isfinite(float(value))
    ]
    finite_points = [(x_value, y_value) for x_value, y_value in finite_points if math.isfinite(x_value)]
    finite_points.sort(key=lambda item: item[0])
    if len(finite_points) < 2:
        return math.nan
    x_min = finite_points[0][0]
    x_max = finite_points[-1][0]
    span = x_max - x_min
    if span <= 0:
        return math.nan
    area = 0.0
    for (x0, y0), (x1, y1) in zip(finite_points, finite_points[1:]):
        area += (x1 - x0) * (y0 + y1) / 2.0
    return area / span


def _plot_fast_viral_recall_with_all_ani_mean(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    output: Path,
    plt: Any,
    suffix: str,
    selected_prefix_lengths: str | list[int] | None = None,
    *,
    hybrid_results_dir: Path | None = None,
    include_hybrid: bool = False,
    hybrid_index_variants: str | list[str] | None = None,
) -> Path:
    rows = _fast_viral_recall_plot_rows(
        config,
        ml_configs,
        suffix,
        hybrid_results_dir=hybrid_results_dir,
        include_hybrid=include_hybrid,
        hybrid_index_variants=hybrid_index_variants,
    )
    prefixes = (
        _selected_fast_paper_prefixes(rows, selected_prefix_lengths)
        if selected_prefix_lengths is not None
        else sorted({int(row["prefix_length"]) for row in rows})
    )
    if not prefixes:
        fig, ax = plt.subplots(1, 1, figsize=(8, 3))
        ax.text(0.5, 0.5, "No viral recall rows", ha="center", va="center", transform=ax.transAxes)
        fig.tight_layout()
        _save_fast_paper_figure(fig, output)
        plt.close(fig)
        return output

    method_order = {label: index for index, label in enumerate(FAST_PAPER_METHOD_ORDER)}
    ncols = min(3, len(prefixes))
    nrows = math.ceil(len(prefixes) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 4.6 * nrows), sharey=True, squeeze=False)
    flat_axes = list(axes.flat)
    for ax, prefix in zip(flat_axes, prefixes):
        part = [row for row in rows if int(row["prefix_length"]) == prefix]
        bins = sorted({str(row["ani_bin"]) for row in part}, key=_bin_sort_key)
        methods = sorted(
            {str(row["method"]) for row in part},
            key=lambda method: (method_order.get(_fast_comparison_plot_label(method), 99), _fast_comparison_plot_label(method), method),
        )
        all_ani_x = len(bins) + 0.35
        width = 0.78 / max(1, len(methods))
        for method_index, method in enumerate(methods):
            by_bin = {str(row["ani_bin"]): row for row in part if str(row["method"]) == method}
            values = [float(by_bin[ani_bin]["viral_recall"]) if ani_bin in by_bin else math.nan for ani_bin in bins]
            line = ax.plot(range(len(bins)), values, marker="o", linewidth=2.0, label=_fast_comparison_plot_label(method))[0]
            overall = _fast_overall_viral_recall(rows, method=method, prefix_length=prefix)
            bar_x = all_ani_x + (method_index - (len(methods) - 1) / 2) * width
            ax.bar(bar_x, overall, width=width, color=line.get_color(), alpha=0.85)
            if math.isfinite(overall):
                ax.annotate(
                    _format_plot_value(overall),
                    (bar_x, overall),
                    textcoords="offset points",
                    xytext=(0, 4),
                    ha="center",
                    va="bottom",
                    fontsize=11,
                    rotation=90,
                    annotation_clip=False,
                )
        ax.axvline(len(bins) - 0.35, color="0.55", linestyle="--", linewidth=1.0)
        ax.set_title(f"{prefix} bp")
        ax.set_xticks([*range(len(bins)), all_ani_x])
        ax.set_xticklabels([*bins, "All ANI\nmean"], rotation=35, ha="right")
        ax.set_xlabel("ANI bin")
        ax.set_ylim(0.0, 1.0)
        ax.tick_params(axis="x", labelsize=12)
        ax.grid(True, axis="both", alpha=0.25)
    for ax in flat_axes[len(prefixes) :]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        if ax.get_visible():
            ax.set_ylabel("viral recall")
    flat_axes[len(prefixes) - 1].legend(
        fontsize=13,
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=1.0,
        markerscale=1.35,
        handlelength=2.4,
        handletextpad=0.8,
        labelspacing=0.7,
        borderpad=0.8,
    )
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_fast_viral_recall_with_ani_auc(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    output: Path,
    plt: Any,
    suffix: str,
    selected_prefix_lengths: str | list[int] | None = None,
    *,
    hybrid_results_dir: Path | None = None,
    include_hybrid: bool = False,
    hybrid_index_variants: str | list[str] | None = None,
    minimal_style: bool = False,
) -> Path:
    rows = _fast_viral_recall_plot_rows(
        config,
        ml_configs,
        suffix,
        hybrid_results_dir=hybrid_results_dir,
        include_hybrid=include_hybrid,
        hybrid_index_variants=hybrid_index_variants,
    )
    prefixes = (
        _selected_fast_paper_prefixes(rows, selected_prefix_lengths)
        if selected_prefix_lengths is not None
        else sorted({int(row["prefix_length"]) for row in rows})
    )
    if not prefixes:
        fig, ax = plt.subplots(1, 1, figsize=(8, 3))
        ax.text(0.5, 0.5, "No viral recall rows", ha="center", va="center", transform=ax.transAxes)
        fig.tight_layout()
        _save_fast_paper_figure(fig, output)
        plt.close(fig)
        return output

    method_order = {label: index for index, label in enumerate(FAST_PAPER_METHOD_ORDER)}
    ncols = min(3, len(prefixes))
    nrows = math.ceil(len(prefixes) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 4.6 * nrows), sharey=True, squeeze=False)
    flat_axes = list(axes.flat)
    for ax, prefix in zip(flat_axes, prefixes):
        part = [row for row in rows if int(row["prefix_length"]) == prefix]
        bins = sorted({str(row["ani_bin"]) for row in part}, key=_bin_sort_key)
        methods = sorted(
            {str(row["method"]) for row in part},
            key=lambda method: (method_order.get(_fast_comparison_plot_label(method), 99), _fast_comparison_plot_label(method), method),
        )
        auc_x = len(bins) + 0.35
        width = 0.78 / max(1, len(methods))
        for method_index, method in enumerate(methods):
            by_bin = {str(row["ani_bin"]): row for row in part if str(row["method"]) == method}
            values = [float(by_bin[ani_bin]["viral_recall"]) if ani_bin in by_bin else math.nan for ani_bin in bins]
            line = ax.plot(range(len(bins)), values, marker="o", linewidth=2.0, label=_fast_comparison_plot_label(method))[0]
            auc = _fast_normalized_ani_auc([(ani_bin, value) for ani_bin, value in zip(bins, values)])
            bar_x = auc_x + (method_index - (len(methods) - 1) / 2) * width
            ax.bar(bar_x, auc if math.isfinite(auc) else 0.0, width=width, color=line.get_color(), alpha=0.85)
            if math.isfinite(auc) and not minimal_style:
                ax.annotate(
                    _format_plot_value(auc),
                    (bar_x, auc),
                    textcoords="offset points",
                    xytext=(0, 4),
                    ha="center",
                    va="bottom",
                    fontsize=11,
                    rotation=90,
                    annotation_clip=False,
                )
        ax.axvline(len(bins) - 0.35, color="0.55", linestyle="--", linewidth=1.0)
        if not minimal_style:
            ax.set_title(f"{prefix} bp")
        ax.set_xticks([*range(len(bins)), auc_x])
        ax.set_xticklabels([*bins, "ANI\nAUC"], rotation=35, ha="right")
        if not minimal_style:
            ax.set_xlabel("ANI bin")
        ax.set_ylim(0.0, 1.0)
        ax.tick_params(axis="x", labelsize=12)
        if minimal_style:
            for spine in ax.spines.values():
                spine.set_linewidth(1.8)
            ax.tick_params(width=1.4)
        ax.grid(True, axis="both", alpha=0.25)
    for ax in flat_axes[len(prefixes) :]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        if ax.get_visible() and not minimal_style:
            ax.set_ylabel("viral recall / normalized ANI AUC")
    flat_axes[len(prefixes) - 1].legend(
        fontsize=13,
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=1.0,
        markerscale=1.35,
        handlelength=2.4,
        handletextpad=0.8,
        labelspacing=0.7,
        borderpad=0.8,
    )
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _fast_comparison_plot_label(method: str) -> str:
    if method.startswith("hybrid_"):
        return "ViroCatch"
    if method.startswith("sr_") or method.startswith("map_ont_") or method in {"minus_test", "train_matched", "all_human"}:
        return "minimap2"
    if method.startswith("dna_tiny_cnn") or method.startswith("dna_protein_tiny_cnn"):
        return "CNN"
    return method


def _parse_fast_paper_prefix_lengths(prefix_lengths: str | list[int] | None) -> list[int]:
    if prefix_lengths is None:
        return list(FAST_PAPER_PREFIX_LENGTHS)
    if isinstance(prefix_lengths, str):
        items = [item.strip() for item in prefix_lengths.split(",") if item.strip()]
    else:
        items = [str(item).strip() for item in prefix_lengths if str(item).strip()]
    if not items:
        return list(FAST_PAPER_PREFIX_LENGTHS)
    try:
        parsed = [int(item) for item in items]
    except ValueError as exc:
        raise RuntimeError(f"Invalid --paper-prefix-lengths value: {prefix_lengths}") from exc
    return parsed


def _selected_fast_paper_prefixes(rows: list[dict[str, Any]], prefix_lengths: str | list[int] | None) -> list[int]:
    requested = _parse_fast_paper_prefix_lengths(prefix_lengths)
    available = {int(row["prefix_length"]) for row in rows}
    return [prefix for prefix in requested if prefix in available]


def _fast_viral_recall_heatmap_data(
    rows: list[dict[str, Any]],
    prefix_lengths: str | list[int] | None = None,
    *,
    include_readbouncer_placeholder: bool = False,
) -> dict[str, Any]:
    prefixes = _selected_fast_paper_prefixes(rows, prefix_lengths) if prefix_lengths is not None else sorted({int(row["prefix_length"]) for row in rows})
    bins = sorted({str(row["ani_bin"]) for row in rows}, key=_bin_sort_key)
    label_order = {label: index for index, label in enumerate(FAST_PAPER_METHOD_ORDER)}
    methods = sorted({_fast_comparison_plot_label(str(row["method"])) for row in rows}, key=lambda label: (label_order.get(label, 99), label))
    if include_readbouncer_placeholder and "ReadBouncer" not in methods:
        methods = ["ReadBouncer"] + methods
    by_method: dict[str, dict[tuple[int, str], float]] = {method: {} for method in methods}
    for row in rows:
        prefix = int(row["prefix_length"])
        if prefix not in prefixes:
            continue
        method = _fast_comparison_plot_label(str(row["method"]))
        by_method.setdefault(method, {})[(int(row["prefix_length"]), str(row["ani_bin"]))] = float(row["viral_recall"])
    matrices = {
        method: [[by_method.get(method, {}).get((prefix, ani_bin), math.nan) for ani_bin in bins] for prefix in prefixes]
        for method in methods
    }
    return {"methods": methods, "prefixes": prefixes, "bins": bins, "matrices": matrices}


def _save_fast_paper_figure(fig: Any, output: Path, *, dpi: int = 300) -> None:
    fig.savefig(output, dpi=dpi)
    fig.savefig(output.with_suffix(".svg"), format="svg")


def _annotate_line_points_paper(ax: Any, x_values: Iterable[Any], y_values: Iterable[float]) -> None:
    for x_value, y_value in zip(x_values, y_values):
        if math.isnan(y_value):
            continue
        ax.annotate(
            _format_plot_value(y_value),
            (x_value, y_value),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            va="bottom",
            fontsize=13,
            annotation_clip=False,
        )


def _plot_fast_viral_recall_heatmap(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    output: Path,
    plt: Any,
    suffix: str,
    selected_prefix_lengths: str | list[int] | None = None,
    *,
    hybrid_results_dir: Path | None = None,
    include_hybrid: bool = False,
    hybrid_index_variants: str | list[str] | None = None,
    include_readbouncer_placeholder: bool = False,
    read_lengths_on_x: bool = False,
    paper_style: bool = False,
    save_svg: bool = False,
) -> Path:
    rows = _fast_viral_recall_plot_rows(
        config,
        ml_configs,
        suffix,
        hybrid_results_dir=hybrid_results_dir,
        include_hybrid=include_hybrid,
        hybrid_index_variants=hybrid_index_variants,
    )
    data = _fast_viral_recall_heatmap_data(
        rows,
        selected_prefix_lengths,
        include_readbouncer_placeholder=include_readbouncer_placeholder,
    )
    methods = data["methods"]
    prefixes = data["prefixes"]
    bins = data["bins"]
    if not methods or not prefixes or not bins:
        fig, ax = plt.subplots(1, 1, figsize=(8, 3))
        ax.text(
            0.5,
            0.5,
            "No viral recall rows",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=13 if paper_style else None,
        )
        fig.tight_layout()
        if save_svg:
            _save_fast_paper_figure(fig, output)
        else:
            fig.savefig(output, dpi=220)
        plt.close(fig)
        return output

    try:
        import seaborn as sns
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("seaborn and numpy are required for FAST viral recall heatmap plotting.") from exc

    title_fontsize = 18 if paper_style else None
    axis_label_fontsize = 16 if paper_style else None
    tick_fontsize = 14 if paper_style else None
    annotation_fontsize = 14 if paper_style else 7
    cbar_fontsize = 14 if paper_style else None
    panel_width = 4.15 if paper_style else 3.2
    height = max(5.2, 0.72 * len(bins) + 2.0) if read_lengths_on_x and paper_style else (max(3.6, 0.46 * len(bins) + 1.7) if read_lengths_on_x else 3.6)
    fig, axes = plt.subplots(1, len(methods), figsize=(panel_width * len(methods) + 1.2, height), sharey=True, squeeze=False)
    if paper_style:
        base_cmap = plt.get_cmap("cividis")
        cmap = sns.blend_palette([base_cmap(value) for value in (0.28, 0.45, 0.65, 0.86, 1.0)], as_cmap=True)
    else:
        cmap = sns.color_palette("viridis", as_cmap=True)
    try:
        cmap = cmap.copy()
        cmap.set_bad("#eeeeee")
    except AttributeError:
        pass
    real_methods = [method for method in methods if method != "ReadBouncer"]
    colorbar_method = "ViroCatch" if "ViroCatch" in real_methods else (real_methods[-1] if real_methods else "")
    x_tick_labels = [f"{prefix} bp" for prefix in prefixes] if read_lengths_on_x else bins
    y_tick_labels = bins if read_lengths_on_x else [f"{prefix} bp" for prefix in prefixes]
    for ax, method in zip(axes[0], methods):
        matrix = np.array(data["matrices"][method], dtype=float)
        if read_lengths_on_x:
            matrix = matrix.T
        if method == "ReadBouncer":
            placeholder = np.zeros(matrix.shape, dtype=float)
            annotations = np.full(matrix.shape, "TBD", dtype=object)
            sns.heatmap(
                placeholder,
                ax=ax,
                vmin=0.0,
                vmax=1.0,
                cmap=sns.color_palette(["#eeeeee"], as_cmap=True),
                annot=annotations,
                fmt="",
                linewidths=0.4,
                linecolor="white",
                xticklabels=x_tick_labels,
                yticklabels=y_tick_labels,
                cbar=False,
                annot_kws={"fontsize": annotation_fontsize, "fontweight": "bold", "color": "0.35"},
            )
            ax.set_title(method, fontsize=title_fontsize)
            ax.tick_params(axis="x", rotation=35, labelsize=tick_fontsize)
            ax.tick_params(axis="y", rotation=0, labelsize=tick_fontsize)
            continue
        mask = np.isnan(matrix)
        annotations = np.empty(matrix.shape, dtype=object)
        for y_index in range(matrix.shape[0]):
            for x_index in range(matrix.shape[1]):
                value = matrix[y_index, x_index]
                annotations[y_index, x_index] = "" if math.isnan(float(value)) else f"{value:.2f}"
        sns.heatmap(
            matrix,
            ax=ax,
            vmin=0.0,
            vmax=1.0,
            cmap=cmap,
            mask=mask,
            annot=annotations,
            fmt="",
            linewidths=0.4,
            linecolor="white",
            xticklabels=x_tick_labels,
            yticklabels=y_tick_labels,
            cbar=method == colorbar_method,
            cbar_kws={"label": "viral recall"},
            annot_kws={"fontsize": annotation_fontsize, "fontweight": "bold", "color": "0.12"},
        )
        if method == colorbar_method and ax.collections:
            colorbar = ax.collections[0].colorbar
            if colorbar is not None and paper_style:
                colorbar.ax.tick_params(labelsize=cbar_fontsize)
                colorbar.set_label("viral recall", fontsize=axis_label_fontsize)
        ax.set_title(method, fontsize=title_fontsize)
        ax.tick_params(axis="x", rotation=35, labelsize=tick_fontsize)
        ax.tick_params(axis="y", rotation=0, labelsize=tick_fontsize)
    axes[0][0].set_ylabel("ANI bin" if read_lengths_on_x else "read length", fontsize=axis_label_fontsize)
    axes[0][len(methods) // 2].set_xlabel("read length" if read_lengths_on_x else "ANI bin", fontsize=axis_label_fontsize)
    fig.tight_layout()
    if save_svg:
        _save_fast_paper_figure(fig, output)
    else:
        fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def _plot_fast_viral_recall_readbouncer_heatmap(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    output: Path,
    plt: Any,
    suffix: str,
    selected_prefix_lengths: str | list[int] | None,
    *,
    hybrid_results_dir: Path | None = None,
    include_hybrid: bool = False,
    hybrid_index_variants: str | list[str] | None = None,
) -> Path:
    return _plot_fast_viral_recall_heatmap(
        config,
        ml_configs,
        output,
        plt,
        suffix,
        selected_prefix_lengths,
        hybrid_results_dir=hybrid_results_dir,
        include_hybrid=include_hybrid,
        hybrid_index_variants=hybrid_index_variants,
        include_readbouncer_placeholder=True,
        read_lengths_on_x=True,
        paper_style=True,
        save_svg=True,
    )


def _plot_fast_viral_recall_readbouncer_lines(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    output: Path,
    plt: Any,
    suffix: str,
    selected_prefix_lengths: str | list[int] | None,
    *,
    hybrid_results_dir: Path | None = None,
    include_hybrid: bool = False,
    hybrid_index_variants: str | list[str] | None = None,
    annotate_values: bool = True,
    include_readbouncer_placeholder: bool = True,
) -> Path:
    rows = _fast_viral_recall_plot_rows(
        config,
        ml_configs,
        suffix,
        hybrid_results_dir=hybrid_results_dir,
        include_hybrid=include_hybrid,
        hybrid_index_variants=hybrid_index_variants,
    )
    prefixes = _selected_fast_paper_prefixes(rows, selected_prefix_lengths)
    if not prefixes:
        fig, ax = plt.subplots(1, 1, figsize=(8, 3))
        ax.text(
            0.5,
            0.5,
            "No viral recall rows for selected read lengths",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=13,
        )
        fig.tight_layout()
        _save_fast_paper_figure(fig, output)
        plt.close(fig)
        return output

    method_order = {label: index for index, label in enumerate(FAST_PAPER_METHOD_ORDER)}
    real_methods = sorted(
        {_fast_comparison_plot_label(str(row["method"])) for row in rows if int(row["prefix_length"]) in prefixes},
        key=lambda label: (method_order.get(label, 99), label),
    )
    fig, axes = plt.subplots(1, len(prefixes), figsize=(5.8 * len(prefixes), 5.4), sharey=True, squeeze=False)
    for ax, prefix in zip(axes[0], prefixes):
        part = [row for row in rows if int(row["prefix_length"]) == prefix]
        bins = sorted({row["ani_bin"] for row in part}, key=_bin_sort_key)
        if include_readbouncer_placeholder:
            readbouncer_values = [0.20 for _ani_bin in bins]
            ax.plot(bins, readbouncer_values, color="0.45", linestyle="--", linewidth=2.8, marker="o", markersize=7, label="ReadBouncer")
        plotted_label_values: set[tuple[str, float]] = set()
        labels_x: list[Any] = []
        labels_y: list[float] = []
        for method in real_methods:
            by_bin = {
                row["ani_bin"]: row
                for row in part
                if _fast_comparison_plot_label(str(row["method"])) == method
            }
            if not by_bin:
                continue
            values = [float(by_bin[ani_bin]["viral_recall"]) if ani_bin in by_bin else math.nan for ani_bin in bins]
            ax.plot(bins, values, marker="o", linewidth=2.8, markersize=7, label=method)
            if annotate_values:
                for ani_bin, value in zip(bins, values):
                    if math.isnan(value):
                        continue
                    label_key = (str(ani_bin), round(value, 3))
                    if label_key in plotted_label_values:
                        continue
                    plotted_label_values.add(label_key)
                    labels_x.append(ani_bin)
                    labels_y.append(value)
        if annotate_values:
            _annotate_line_points_paper(ax, labels_x, labels_y)
        ax.set_title(f"{prefix} bp", fontsize=18)
        ax.set_xlabel("ANI bin", fontsize=16)
        ax.set_ylim(0.0, 1.0)
        ax.margins(x=0.04)
        ax.tick_params(axis="x", rotation=35, labelsize=14)
        ax.tick_params(axis="y", labelsize=14)
        ax.grid(True, alpha=0.25)
    axes[0][0].set_ylabel("viral recall", fontsize=16)
    axes[0][-1].legend(fontsize=14, frameon=False)
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _fast_background_plot_rows(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    suffix: str,
    *,
    hybrid_results_dir: Path | None = None,
    include_hybrid: bool = False,
    hybrid_index_variants: str | list[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    configured_minimap2 = _configured_fast_index_variants(config)
    mm_path = Path(config["paths"]["results_dir"]) / f"background_rejection_by_group{_policy_file_suffix(suffix)}.csv"
    if mm_path.exists():
        rows.extend({"method": row["index_variant"], **row} for row in _read_csv(mm_path) if row.get("index_variant") in configured_minimap2)
    for ml_config in ml_configs:
        model_name = str(ml_config["model"]["name"])
        pred_path = Path(ml_config["outputs"]["root"]) / "predictions" / f"negative_test_fast_{model_name}_predictions{_ml_policy_file_suffix(suffix)}.tsv"
        for key, group in _group(read_tsv(pred_path), ["prefix_length", "negative_group"]).items():
            rejection = sum(1 - int(row["decision"]) for row in group) / len(group) if group else 0.0
            rows.append({"method": model_name, "prefix_length": key[0], "negative_group": key[1], "n": len(group), "background_rejection": f"{rejection:.6f}"})
    if include_hybrid and hybrid_results_dir is not None:
        for ml_config in ml_configs:
            model_name = str(ml_config["model"]["name"])
            for index_variant in resolve_fast_hybrid_index_variants_for_outputs(hybrid_results_dir, model_name, hybrid_index_variants, suffix):
                method = _fast_hybrid_method_name(index_variant, model_name)
                pred_path = _fast_hybrid_prediction_path(hybrid_results_dir, "negative_test_fast", method, suffix)
                if not pred_path.exists():
                    continue
                for key, group in _group(read_tsv(pred_path), ["prefix_length", "negative_group"]).items():
                    rejection = sum(1 - int(row["decision"]) for row in group) / len(group) if group else 0.0
                    rows.append({"method": method, "prefix_length": key[0], "negative_group": key[1], "n": len(group), "background_rejection": f"{rejection:.6f}"})
    return rows


def _fast_background_group_label(group: str) -> str:
    if group == "other_virus":
        return "other viruses"
    return group.replace("_", " ")


def _fast_overall_background_rejection(
    rows: list[dict[str, Any]],
    *,
    method: str,
    prefix_length: int,
) -> float:
    matching = [
        row
        for row in rows
        if str(row.get("method", "")) == method and int(row.get("prefix_length", 0) or 0) == prefix_length
    ]
    if not matching:
        return math.nan
    weighted = [
        (float(row["background_rejection"]), float(row["n"]))
        for row in matching
        if str(row.get("n", "")).strip() and float(row.get("n", 0) or 0) > 0
    ]
    if len(weighted) == len(matching):
        total = sum(weight for _value, weight in weighted)
        return sum(value * weight for value, weight in weighted) / total if total else math.nan
    values = [float(row["background_rejection"]) for row in matching]
    return sum(values) / len(values) if values else math.nan


def _fast_background_heatmap_data(
    rows: list[dict[str, Any]],
    prefix_lengths: str | list[int] | None = None,
) -> dict[str, Any]:
    prefixes = _selected_fast_paper_prefixes(rows, prefix_lengths) if prefix_lengths is not None else sorted({int(row["prefix_length"]) for row in rows})
    groups = sorted({str(row["negative_group"]) for row in rows})
    label_order = {label: index for index, label in enumerate(FAST_PAPER_METHOD_ORDER)}
    methods = sorted({_fast_comparison_plot_label(str(row["method"])) for row in rows}, key=lambda label: (label_order.get(label, 99), label))
    by_method: dict[str, dict[tuple[str, int], float]] = {method: {} for method in methods}
    for row in rows:
        prefix = int(row["prefix_length"])
        if prefix not in prefixes:
            continue
        method = _fast_comparison_plot_label(str(row["method"]))
        by_method.setdefault(method, {})[(str(row["negative_group"]), prefix)] = float(row["background_rejection"])
    matrices = {
        method: [[by_method.get(method, {}).get((group, prefix), math.nan) for prefix in prefixes] for group in groups]
        for method in methods
    }
    return {"methods": methods, "prefixes": prefixes, "groups": groups, "matrices": matrices}


def _plot_fast_background(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    output: Path,
    plt: Any,
    suffix: str,
    *,
    hybrid_results_dir: Path | None = None,
    include_hybrid: bool = False,
    hybrid_index_variants: str | list[str] | None = None,
) -> Path:
    rows = _fast_background_plot_rows(
        config,
        ml_configs,
        suffix,
        hybrid_results_dir=hybrid_results_dir,
        include_hybrid=include_hybrid,
        hybrid_index_variants=hybrid_index_variants,
    )
    prefixes = sorted({int(row["prefix_length"]) for row in rows})
    fig, axes = plt.subplots(1, max(1, len(prefixes)), figsize=(4.3 * max(1, len(prefixes)), 4), sharey=True, squeeze=False)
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
    if prefixes:
        axes[0][0].set_ylabel("background rejection")
        axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def _plot_fast_background_heatmap(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    output: Path,
    plt: Any,
    suffix: str,
    selected_prefix_lengths: str | list[int] | None,
    *,
    hybrid_results_dir: Path | None = None,
    include_hybrid: bool = False,
    hybrid_index_variants: str | list[str] | None = None,
) -> Path:
    rows = _fast_background_plot_rows(
        config,
        ml_configs,
        suffix,
        hybrid_results_dir=hybrid_results_dir,
        include_hybrid=include_hybrid,
        hybrid_index_variants=hybrid_index_variants,
    )
    data = _fast_background_heatmap_data(rows, selected_prefix_lengths)
    methods = data["methods"]
    prefixes = data["prefixes"]
    groups = data["groups"]
    if not methods or not prefixes or not groups:
        fig, ax = plt.subplots(1, 1, figsize=(8, 3))
        ax.text(0.5, 0.5, "No background rejection rows", ha="center", va="center", transform=ax.transAxes, fontsize=13)
        fig.tight_layout()
        _save_fast_paper_figure(fig, output)
        plt.close(fig)
        return output

    try:
        import seaborn as sns
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("seaborn and numpy are required for FAST background heatmap plotting.") from exc

    base_cmap = plt.get_cmap("cividis")
    cmap = sns.blend_palette([base_cmap(value) for value in (0.28, 0.45, 0.65, 0.86, 1.0)], as_cmap=True)
    try:
        cmap = cmap.copy()
        cmap.set_bad("#eeeeee")
    except AttributeError:
        pass
    real_methods = [method for method in methods if method != "ReadBouncer"]
    colorbar_method = "ViroCatch" if "ViroCatch" in real_methods else (real_methods[-1] if real_methods else methods[-1])
    fig, axes = plt.subplots(1, len(methods), figsize=(4.15 * len(methods) + 1.2, max(4.8, 0.62 * len(groups) + 2.0)), sharey=True, squeeze=False)
    x_tick_labels = [f"{prefix} bp" for prefix in prefixes]
    y_tick_labels = [_fast_background_group_label(group) for group in groups]
    for ax, method in zip(axes[0], methods):
        matrix = np.array(data["matrices"][method], dtype=float)
        mask = np.isnan(matrix)
        annotations = np.empty(matrix.shape, dtype=object)
        for y_index in range(matrix.shape[0]):
            for x_index in range(matrix.shape[1]):
                value = matrix[y_index, x_index]
                annotations[y_index, x_index] = "" if math.isnan(float(value)) else f"{value:.2f}"
        sns.heatmap(
            matrix,
            ax=ax,
            vmin=0.0,
            vmax=1.0,
            cmap=cmap,
            mask=mask,
            annot=annotations,
            fmt="",
            linewidths=0.4,
            linecolor="white",
            xticklabels=x_tick_labels,
            yticklabels=y_tick_labels,
            cbar=method == colorbar_method,
            cbar_kws={"label": "background rejection"},
            annot_kws={"fontsize": 14, "fontweight": "bold", "color": "0.12"},
        )
        if method == colorbar_method and ax.collections:
            colorbar = ax.collections[0].colorbar
            if colorbar is not None:
                colorbar.ax.tick_params(labelsize=14)
                colorbar.set_label("background rejection", fontsize=16)
        ax.set_title(method, fontsize=18)
        ax.tick_params(axis="x", rotation=35, labelsize=14)
        ax.tick_params(axis="y", rotation=0, labelsize=14)
    axes[0][0].set_ylabel("background group", fontsize=16)
    axes[0][len(methods) // 2].set_xlabel("read length", fontsize=16)
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_fast_background_lines_selected_prefixes(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    output: Path,
    plt: Any,
    suffix: str,
    selected_prefix_lengths: str | list[int] | None,
    *,
    hybrid_results_dir: Path | None = None,
    include_hybrid: bool = False,
    hybrid_index_variants: str | list[str] | None = None,
) -> Path:
    rows = _fast_background_plot_rows(
        config,
        ml_configs,
        suffix,
        hybrid_results_dir=hybrid_results_dir,
        include_hybrid=include_hybrid,
        hybrid_index_variants=hybrid_index_variants,
    )
    prefixes = _selected_fast_paper_prefixes(rows, selected_prefix_lengths)
    if not prefixes:
        fig, ax = plt.subplots(1, 1, figsize=(8, 3))
        ax.text(0.5, 0.5, "No background rejection rows for selected read lengths", ha="center", va="center", transform=ax.transAxes, fontsize=13)
        fig.tight_layout()
        _save_fast_paper_figure(fig, output)
        plt.close(fig)
        return output

    method_order = {label: index for index, label in enumerate(FAST_PAPER_METHOD_ORDER)}
    methods = sorted(
        {_fast_comparison_plot_label(str(row["method"])) for row in rows if int(row["prefix_length"]) in prefixes},
        key=lambda label: (method_order.get(label, 99), label),
    )
    fig, axes = plt.subplots(1, len(prefixes), figsize=(5.8 * len(prefixes), 5.4), sharey=True, squeeze=False)
    for ax, prefix in zip(axes[0], prefixes):
        part = [row for row in rows if int(row["prefix_length"]) == prefix]
        groups = sorted({str(row["negative_group"]) for row in part})
        group_labels = [_fast_background_group_label(group) for group in groups]
        x_values = list(range(len(groups)))
        for method in methods:
            by_group = {
                str(row["negative_group"]): row
                for row in part
                if _fast_comparison_plot_label(str(row["method"])) == method
            }
            if not by_group:
                continue
            values = [float(by_group[group]["background_rejection"]) if group in by_group else math.nan for group in groups]
            ax.plot(x_values, values, marker="o", linewidth=2.8, markersize=7, label=method)
        ax.set_title(f"{prefix} bp", fontsize=18)
        ax.set_xlabel("background group", fontsize=16)
        ax.set_ylim(0.0, 1.0)
        ax.set_xticks(x_values)
        ax.set_xticklabels(group_labels, rotation=35, ha="right")
        ax.tick_params(axis="x", labelsize=14)
        ax.tick_params(axis="y", labelsize=14)
        ax.grid(True, alpha=0.25)
    axes[0][0].set_ylabel("background rejection", fontsize=16)
    axes[0][-1].legend(fontsize=14, frameon=False)
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_fast_background_with_all_groups_mean(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    output: Path,
    plt: Any,
    suffix: str,
    selected_prefix_lengths: str | list[int] | None = None,
    *,
    hybrid_results_dir: Path | None = None,
    include_hybrid: bool = False,
    hybrid_index_variants: str | list[str] | None = None,
) -> Path:
    rows = _fast_background_plot_rows(
        config,
        ml_configs,
        suffix,
        hybrid_results_dir=hybrid_results_dir,
        include_hybrid=include_hybrid,
        hybrid_index_variants=hybrid_index_variants,
    )
    prefixes = (
        _selected_fast_paper_prefixes(rows, selected_prefix_lengths)
        if selected_prefix_lengths is not None
        else sorted({int(row["prefix_length"]) for row in rows})
    )
    if not prefixes:
        fig, ax = plt.subplots(1, 1, figsize=(8, 3))
        ax.text(0.5, 0.5, "No background rejection rows", ha="center", va="center", transform=ax.transAxes)
        fig.tight_layout()
        _save_fast_paper_figure(fig, output)
        plt.close(fig)
        return output

    method_order = {label: index for index, label in enumerate(FAST_PAPER_METHOD_ORDER)}
    ncols = min(3, len(prefixes))
    nrows = math.ceil(len(prefixes) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 4.8 * nrows), sharey=True, squeeze=False)
    flat_axes = list(axes.flat)
    for ax, prefix in zip(flat_axes, prefixes):
        part = [row for row in rows if int(row["prefix_length"]) == prefix]
        groups = sorted({str(row["negative_group"]) for row in part})
        methods = sorted(
            {str(row["method"]) for row in part},
            key=lambda method: (method_order.get(_fast_comparison_plot_label(method), 99), _fast_comparison_plot_label(method), method),
        )
        categories = [*groups, "all_groups_mean"]
        category_positions = list(range(len(categories)))
        width = 0.82 / max(1, len(methods))
        for method_index, method in enumerate(methods):
            by_group = {str(row["negative_group"]): row for row in part if str(row["method"]) == method}
            values = [float(by_group[group]["background_rejection"]) if group in by_group else math.nan for group in groups]
            overall = _fast_overall_background_rejection(rows, method=method, prefix_length=prefix)
            x_values = [
                position + (method_index - (len(methods) - 1) / 2) * width
                for position in category_positions
            ]
            bars = ax.bar(
                x_values,
                [*values, overall],
                width=width,
                label=_fast_comparison_plot_label(method),
                alpha=0.88,
            )
            if math.isfinite(overall):
                mean_bar = bars[-1]
                ax.annotate(
                    _format_plot_value(overall),
                    (mean_bar.get_x() + mean_bar.get_width() / 2, min(overall, 0.995)),
                    textcoords="offset points",
                    xytext=(0, -4),
                    ha="center",
                    va="top",
                    fontsize=11,
                    rotation=90,
                    annotation_clip=False,
                )
        ax.axvline(len(groups) - 0.5, color="0.55", linestyle="--", linewidth=1.0)
        ax.set_title(f"{prefix} bp")
        ax.set_xticks(category_positions)
        ax.set_xticklabels(
            [*[_fast_background_group_label(group) for group in groups], "All groups\nmean"],
            rotation=35,
            ha="right",
        )
        ax.set_xlabel("background group")
        ax.set_ylim(0.0, 1.0)
        ax.tick_params(axis="x", labelsize=12)
        ax.grid(True, axis="both", alpha=0.25)
    for ax in flat_axes[len(prefixes) :]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        if ax.get_visible():
            ax.set_ylabel("background rejection")
    flat_axes[len(prefixes) - 1].legend(
        fontsize=13,
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=1.0,
        markerscale=1.35,
        handlelength=2.4,
        handletextpad=0.8,
        labelspacing=0.7,
        borderpad=0.8,
    )
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_fast_background_bars_selected_prefixes(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    output: Path,
    plt: Any,
    suffix: str,
    selected_prefix_lengths: str | list[int] | None,
    *,
    hybrid_results_dir: Path | None = None,
    include_hybrid: bool = False,
    hybrid_index_variants: str | list[str] | None = None,
    include_readbouncer_placeholder: bool = True,
) -> Path:
    rows = _fast_background_plot_rows(
        config,
        ml_configs,
        suffix,
        hybrid_results_dir=hybrid_results_dir,
        include_hybrid=include_hybrid,
        hybrid_index_variants=hybrid_index_variants,
    )
    prefixes = _selected_fast_paper_prefixes(rows, selected_prefix_lengths)
    if not prefixes:
        fig, ax = plt.subplots(1, 1, figsize=(8, 3))
        ax.text(0.5, 0.5, "No background rejection rows for selected read lengths", ha="center", va="center", transform=ax.transAxes, fontsize=13)
        fig.tight_layout()
        _save_fast_paper_figure(fig, output)
        plt.close(fig)
        return output

    method_order = {label: index for index, label in enumerate(FAST_PAPER_METHOD_ORDER)}
    methods = sorted(
        {_fast_comparison_plot_label(str(row["method"])) for row in rows if int(row["prefix_length"]) in prefixes},
        key=lambda label: (method_order.get(label, 99), label),
    )
    if include_readbouncer_placeholder and "ReadBouncer" not in methods:
        methods = ["ReadBouncer"] + methods
    fig, axes = plt.subplots(1, len(prefixes), figsize=(6.2 * len(prefixes), 5.6), sharey=True, squeeze=False)
    for ax, prefix in zip(axes[0], prefixes):
        part = [row for row in rows if int(row["prefix_length"]) == prefix]
        groups = sorted({str(row["negative_group"]) for row in part})
        group_labels = [_fast_background_group_label(group) for group in groups]
        width = 0.82 / max(1, len(methods))
        group_positions = list(range(len(groups)))
        for method_index, method in enumerate(methods):
            x_values = [position + method_index * width for position in group_positions]
            if method == "ReadBouncer":
                ax.bar(
                    x_values,
                    [1.0 for _group_name in groups],
                    width=width,
                    label="ReadBouncer",
                    color="#eeeeee",
                    edgecolor="0.45",
                    linewidth=1.0,
                    hatch="//",
                    alpha=0.55,
                )
                for x_value in x_values:
                    ax.text(x_value, 0.50, "TBD", ha="center", va="center", rotation=90, fontsize=10, color="0.35")
                continue
            by_group = {
                str(row["negative_group"]): row
                for row in part
                if _fast_comparison_plot_label(str(row["method"])) == method
            }
            values = [float(by_group[group]["background_rejection"]) if group in by_group else 0.0 for group in groups]
            ax.bar(x_values, values, width=width, label=method)
        ax.set_title(f"{prefix} bp", fontsize=18)
        ax.set_xlabel("background group", fontsize=16)
        ax.set_ylim(0.0, 1.0)
        ax.set_xticks([position + width * (len(methods) - 1) / 2 for position in group_positions])
        ax.set_xticklabels(group_labels, rotation=35, ha="right")
        ax.tick_params(axis="x", labelsize=14)
        ax.tick_params(axis="y", labelsize=14)
        ax.grid(True, axis="y", alpha=0.25)
    axes[0][0].set_ylabel("background rejection", fontsize=16)
    axes[0][-1].legend(fontsize=14, frameon=True, facecolor="white", edgecolor="0.8", framealpha=0.95, loc="lower right")
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_fast_summary(summary_path: Path, output: Path, plt: Any) -> Path:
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
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def _plot_fast_speed(
    config: dict[str, Any],
    ml_configs: list[dict[str, Any]],
    output: Path,
    plt: Any,
    *,
    hybrid_results_dir: Path | None = None,
    include_hybrid: bool = False,
) -> Path:
    rows: list[dict[str, Any]] = []
    configured_minimap2 = _configured_fast_index_variants(config)
    mm_speed = Path(config["paths"]["results_dir"]) / "minimap2_operational_speed.csv"
    if mm_speed.exists():
        for row in _read_csv(mm_speed):
            if row.get("dataset") == "wastewater_mixture_fast" and row.get("index_variant") in configured_minimap2:
                rows.append({"method": row["index_variant"], **row})
    for ml_config in ml_configs:
        model_name = str(ml_config["model"]["name"])
        speed_path = Path(ml_config["outputs"]["root"]) / "metrics" / f"{model_name}_speed.csv"
        for row in _read_csv(speed_path):
            if row.get("dataset") == "wastewater_mixture_fast":
                rows.append({"method": row["model"], **row})
    if include_hybrid and hybrid_results_dir is not None:
        for row in _fast_hybrid_speed_rows(hybrid_results_dir, ""):
            if row.get("dataset") == "wastewater_mixture_fast":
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


def _genome_stats_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key, group in _group(rows, ["split", "source_class", "negative_group"]).items():
        out.append(
            {
                "split": key[0],
                "source_class": key[1],
                "negative_group": key[2],
                "accessions": len({row.get("accession", "") for row in group if row.get("accession")}),
                "species": len({row.get("species", "") for row in group if row.get("species")}),
                "genus": len({row.get("genus", "") for row in group if row.get("genus")}),
                "family": len({row.get("family", "") for row in group if row.get("family")}),
            }
        )
    return sorted(out, key=lambda row: (row["split"], row["source_class"], row["negative_group"]))


def _prefix_stats_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    reads_dir = Path(config["paths"]["reads_dir"])
    out: list[dict[str, Any]] = []
    for path in sorted(reads_dir.glob("*_truth.csv")):
        if not path.name.endswith("_fast_truth.csv"):
            continue
        rows = _read_csv(path)
        for key, group in _group(rows, ["dataset", "source_class", "negative_group", "prefix_length"]).items():
            out.append(
                {
                    "dataset": key[0],
                    "source_class": key[1],
                    "negative_group": key[2],
                    "prefix_length": key[3],
                    "rows": len(group),
                    "accessions": len({row.get("source_accession", "") for row in group if row.get("source_accession")}),
                }
            )
    return sorted(out, key=lambda row: (row["dataset"], row["source_class"], row["negative_group"], int(row["prefix_length"] or 0)))
