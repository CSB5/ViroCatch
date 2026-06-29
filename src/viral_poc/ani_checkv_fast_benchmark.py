from __future__ import annotations

import csv
import random
import re
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

from .ani_benchmark import (
    ANI_BENCHMARK_PREDICTION_COLUMNS,
    _adaptive_sampling_poc_summary,
    _as_characterization_config,
    _background_rejection_by_group,
    _binary_metrics,
    _bin_label,
    _bin_sort_key,
    _config_with_minimap2_background_rejection,
    _final_paf_path,
    _group,
    _mapping_speed_row,
    _minimap2_threshold_policy_specs,
    _output_key_suffix,
    _plot_ani_benchmark,
    _policy_file_suffix,
    _prediction_rows,
    _read_csv,
    _read_optional_csv,
    _select_minimap2_params,
    _selected_fields,
    _selected_params_path,
    _viral_recall_by_ani,
    _virus_fields,
    _wastewater_enrichment,
    _write_csv,
    _write_index_fastas,
    _write_truth_fasta,
    _write_virus_fasta,
    ani_selection_bin,
)
from .ani_fast_benchmark import (
    FAST_TRUTH_COLUMNS,
    build_fast_negative_split_rows,
    compare_ani_fast_cnn_minimap2_many,
    generate_ani_fast_reads,
    minimap2_fast_presets,
    write_fast_dataset_stats,
    _generate_fast_truth_and_prefixes,
    _legacy_metric_dataset_rows,
    _legacy_metric_speed_rows,
    _metadata_output_path,
    _write_fast_wastewater_mixture,
)
from .characterization import is_phage_row, load_human_host_accessions, require_tools, tool_env
from .fasta import iter_fasta, normalize_accession, write_fasta
from .minimap2 import build_index, parse_paf_best, run_mapping
from .utils import ensure_dir, load_config, read_tsv, write_tsv


CHECKV_FAST_INDEX_VARIANT = "train_matched"
CHECKV_FAST_METHOD = "minimap2_train_matched"
CHECKV_FAST_FAMILY_DATASET = "family_out"
CHECKV_FAST_SPECIES_OUT_EXPERIMENT_PREFIX = "species_out_"
CHECKV_FAST_DEFAULT_FAMILIES = [
    "Astroviridae",
    "Caliciviridae",
    "Reoviridae",
    "Orthomyxoviridae",
    "Coronaviridae",
    "Adenoviridae",
]

EXCLUSION_FIELDS = [
    "accession",
    "organism_name",
    "species",
    "genus",
    "family",
    "host",
    "nuc_completeness",
    "reason",
]

EXPERIMENT_MANIFEST_FIELDS = [
    "experiment_id",
    "positive_train_accessions",
    "positive_validation_accessions",
    "positive_test_accessions",
    "negative_train_accessions",
    "negative_validation_accessions",
    "negative_test_accessions",
    "minimap2_index_fasta",
    "cnn_train_manifest",
    "validation_truth",
    "test_truth",
]


def load_checkv_fast_config(path: str | Path) -> dict[str, Any]:
    config = load_config(path)
    config["_config_path"] = str(path)
    return config


def prepare_checkv_fast_human_virus_pool(config: dict[str, Any], force: bool = False) -> dict[str, str]:
    """Curate human-infecting target viruses and write reusable FAST metadata."""
    _ensure_checkv_fast_dirs(config)
    if force:
        _clear_checkv_fast_prepare_outputs(config)
    viruses, excluded = curate_human_infecting_viruses(config)
    human_path = _metadata_output_path(config, "human_viruses_csv", "human_infecting_viruses_curated.csv")
    audit_path = Path(config["paths"]["metadata_dir"]) / "human_infecting_viruses_excluded_audit.csv"
    _write_csv(human_path, viruses, _virus_fields())
    _write_csv(audit_path, excluded, EXCLUSION_FIELDS)
    print(f"[checkv-fast] curated human target viruses: {len(viruses)} -> {human_path}", flush=True)
    print(f"[checkv-fast] excluded audit rows: {len(excluded)} -> {audit_path}", flush=True)
    exclusion_counts = Counter(str(row.get("reason", "")) for row in excluded)
    print(f"[checkv-fast] exclusion reason counts: {dict(exclusion_counts)}", flush=True)
    min_expected = int(config.get("curation", {}).get("min_human_target_viruses", 100))
    if len(viruses) < min_expected:
        print(
            "[checkv-fast] WARNING: curated human target-virus count is "
            f"{len(viruses)}, below sanity threshold {min_expected}. "
            "Review the exclusion audit before running ANI.",
            flush=True,
        )

    fasta_dir = _checkv_fasta_dir(config)
    _write_checkv_per_genome_fastas(config, viruses, fasta_dir)
    negative_rows = build_fast_negative_split_rows(config, viruses)
    split_path = _metadata_output_path(config, "split_assignments", "checkv_fast_split_assignments.tsv")
    negative_path = _metadata_output_path(config, "negative_genomes", "checkv_fast_negative_genomes.tsv")
    write_tsv(split_path, negative_rows, _fast_split_fields())
    write_tsv(negative_path, [row for row in negative_rows if row.get("ml_split") in {"val", "test"}], _fast_split_fields())
    outputs = {
        "human_viruses": str(human_path),
        "excluded_audit": str(audit_path),
        "checkv_fasta_dir": str(fasta_dir),
        "split_assignments": str(split_path),
        "negative_genomes": str(negative_path),
    }
    outputs.update({key: str(value) for key, value in write_fast_dataset_stats(config).items()})
    return outputs


def curate_human_infecting_viruses(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fasta_path = Path(config["inputs"]["refseq_viral_fasta"])
    metadata_path = Path(config["inputs"]["refseq_viral_metadata"])
    if not fasta_path.exists():
        raise RuntimeError(f"Missing RefSeq Viral FASTA: {fasta_path}")
    if not metadata_path.exists():
        raise RuntimeError(f"Missing RefSeq Viral metadata: {metadata_path}")
    host_accessions = load_human_host_accessions(_as_characterization_config(config))
    host_text_by_acc = _virus_host_text_by_accession(Path(config["inputs"]["virus_host_db"]))
    fasta_records = {normalize_accession(record.record_id): record for record in iter_fasta(fasta_path)}
    viruses: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    with open(metadata_path, "r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            accession = normalize_accession(raw.get("Accession", raw.get("accession", "")))
            if not accession:
                continue
            record = fasta_records.get(accession)
            host = raw.get("Host", "")
            host_text = f"{host} {host_text_by_acc.get(accession, '')}"
            completeness = raw.get("Nuc_Completeness", "")
            row = _curated_metadata_row(config, raw, record.sequence if record else "", host_text)
            reason = curated_human_virus_exclusion_reason(row, accession, host_accessions, bool(record), completeness)
            if reason:
                excluded.append(
                    {
                        "accession": accession,
                        "organism_name": raw.get("Organism_Name", ""),
                        "species": row.get("species", ""),
                        "genus": row.get("genus", ""),
                        "family": row.get("family", ""),
                        "host": host_text.strip(),
                        "nuc_completeness": completeness,
                        "reason": reason,
                    }
                )
                continue
            row["sequence_id"] = record.record_id
            row["length"] = len(record.sequence)
            viruses.append(row)
    deduped = sorted({row["accession"]: row for row in viruses}.values(), key=lambda row: row["accession"])
    if not deduped:
        raise RuntimeError("No curated complete human-infecting viral target genomes were selected.")
    return deduped, excluded


def curated_human_virus_exclusion_reason(
    row: dict[str, Any],
    accession: str,
    human_host_accessions: set[str],
    has_fasta: bool,
    completeness: str,
) -> str:
    if not has_fasta:
        return "missing_refseq_fasta_record"
    if str(completeness).strip().lower() != "complete":
        return "not_complete_genome"
    host_text = str(row.get("host", "")).lower()
    metadata_human = "homo sapiens" in host_text or "human" in host_text
    if human_host_accessions and accession not in human_host_accessions and not metadata_human:
        return "not_human_host"
    if not human_host_accessions and not metadata_human:
        return "not_human_host"
    if _is_phage_like_target(row):
        return "phage_like_not_human_target"
    if _is_plant_virus_like_target(row):
        return "plant_virus_like_not_human_target"
    return ""


def compute_checkv_fast_ani(config: dict[str, Any], workers: int | None = None, force: bool = False) -> dict[str, str]:
    """Run the CheckV-inspired all-vs-all ANI pipeline."""
    require_tools(_as_characterization_config(config), ["makeblastdb", "blastn"])
    workers = int(workers or config.get("ani", {}).get("workers", 16))
    outdir = _checkv_ani_dir(config)
    copied = Path(config["paths"]["metadata_dir"]) / "checkv_pairwise_ani.tsv"
    if force:
        if outdir.exists():
            shutil.rmtree(outdir)
        copied.unlink(missing_ok=True)
    outdir = ensure_dir(outdir)
    fasta_dir = _checkv_fasta_dir(config)
    human_csv = _metadata_output_path(config, "human_viruses_csv", "human_infecting_viruses_curated.csv")
    if not human_csv.exists():
        raise RuntimeError(f"Missing curated human-virus CSV: {human_csv}. Run script 45 first.")
    if not fasta_dir.exists():
        raise RuntimeError(f"Missing per-genome FASTA directory: {fasta_dir}. Run script 45 first.")

    pairwise = outdir / "allvsall_ani_pairwise.tsv"
    if pairwise.exists():
        print(f"[checkv-fast ANI] using existing pairwise ANI: {pairwise}", flush=True)
    else:
        accessions = _build_checkv_blast_db(config, human_csv, fasta_dir, outdir)
        _run_checkv_blast_chunks(config, fasta_dir, outdir, accessions, workers)
        _compute_checkv_pairwise_ani(config, outdir, workers)
    if pairwise.exists():
        shutil.copyfile(pairwise, copied)
    return {"checkv_pairwise_ani": str(copied), "checkv_ani_dir": str(outdir)}


def select_checkv_fast_ani_splits(config: dict[str, Any]) -> dict[str, str]:
    """Select validation/test genomes using high-quality CheckV-style ANI hits."""
    _ensure_checkv_fast_dirs(config)
    human_path = _metadata_output_path(config, "human_viruses_csv", "human_infecting_viruses_curated.csv")
    pairwise_path = Path(config["paths"]["metadata_dir"]) / "checkv_pairwise_ani.tsv"
    if not human_path.exists():
        raise RuntimeError(f"Missing curated human-virus CSV: {human_path}. Run script 45 first.")
    if not pairwise_path.exists():
        fallback = _checkv_ani_dir(config) / "allvsall_ani_pairwise.tsv"
        if fallback.exists():
            pairwise_path = fallback
        else:
            raise RuntimeError(f"Missing CheckV ANI pairwise table: {pairwise_path}. Run script 46 first.")
    viruses = _read_csv(human_path)
    selected, summary = _select_checkv_splits(config, viruses, _read_checkv_pairwise(pairwise_path))
    selected_path = _metadata_output_path(config, "selected_genomes_csv", "checkv_ani_selected_genomes.csv")
    summary_path = Path(config["paths"]["metadata_dir"]) / "checkv_ani_bin_summary.csv"
    _write_csv(selected_path, selected, _selected_fields())
    _write_csv(summary_path, summary, ["ani_bin", "role", "candidates", "selected", "target", "deficit"])
    _write_train_matched_fastas(config, viruses, selected)
    _write_base_cnn_positive_manifest(config, viruses, selected)
    _write_experiment_manifest(config, viruses, selected)
    print(f"[checkv-fast split] selected genomes -> {selected_path}", flush=True)
    return {
        "selected_genomes": str(selected_path),
        "bin_summary": str(summary_path),
        "experiment_manifest": str(_experiment_manifest_path(config)),
    }


def generate_checkv_fast_reads(
    config: dict[str, Any],
    workers: int | None = None,
    datasets: list[str] | None = None,
    force: bool = False,
) -> dict[str, str]:
    if datasets is None and not force:
        return generate_ani_fast_reads(config, workers=workers)
    require_tools(config, ["badread"])
    if workers is not None:
        config.setdefault("badread", {})["workers"] = int(workers)
    reads_dir = ensure_dir(config["paths"]["reads_dir"])
    requested = datasets or [
        "viral_validation_fast",
        "viral_test_fast",
        "negative_validation_fast",
        "negative_test_fast",
        "wastewater_mixture_fast",
    ]
    valid = {
        "viral_validation_fast",
        "viral_test_fast",
        "negative_validation_fast",
        "negative_test_fast",
        "wastewater_mixture_fast",
    }
    unknown = sorted(set(requested) - valid)
    if unknown:
        raise RuntimeError(f"Unknown FAST datasets for CheckV read generation: {unknown}")
    if force:
        for dataset in requested:
            _unlink_fast_dataset(reads_dir, dataset)

    outputs: dict[str, str] = {}
    selected_path = _metadata_output_path(config, "selected_genomes_csv", "checkv_ani_selected_genomes.csv")
    if any(dataset in requested for dataset in ["viral_validation_fast", "viral_test_fast"]):
        selected = _read_csv(selected_path)
        if not selected:
            raise RuntimeError(f"No CheckV FAST selected viral genomes found: {selected_path}. Run script 47 first.")
        for role, dataset in [("validation", "viral_validation_fast"), ("test", "viral_test_fast")]:
            if dataset not in requested:
                continue
            rows = [row for row in selected if row.get("role") == role]
            truth_path, fasta_path = _generate_fast_truth_and_prefixes(config, rows, dataset, reads_dir, viral=True)
            outputs[f"{dataset}_truth"] = str(truth_path)
            outputs[f"{dataset}_fasta"] = str(fasta_path)

    if any(dataset in requested for dataset in ["negative_validation_fast", "negative_test_fast"]):
        split_path = _metadata_output_path(config, "split_assignments", "checkv_fast_split_assignments.tsv")
        negative_rows = read_tsv(split_path)
        for split_name, dataset in [("val", "negative_validation_fast"), ("test", "negative_test_fast")]:
            if dataset not in requested:
                continue
            rows = [row for row in negative_rows if row.get("ml_split") == split_name]
            truth_path, fasta_path = _generate_fast_truth_and_prefixes(config, rows, dataset, reads_dir, viral=False)
            outputs[f"{dataset}_truth"] = str(truth_path)
            outputs[f"{dataset}_fasta"] = str(fasta_path)

    if "wastewater_mixture_fast" in requested:
        mix_truth, mix_fasta = _write_fast_wastewater_mixture(config)
        outputs["wastewater_mixture_fast_truth"] = str(mix_truth)
        outputs["wastewater_mixture_fast_fasta"] = str(mix_fasta)
    outputs.update({key: str(value) for key, value in write_fast_dataset_stats(config).items()})
    return outputs


def _unlink_fast_dataset(reads_dir: Path, dataset: str) -> None:
    for suffix in ["truth.csv", "prefixes.fasta"]:
        (reads_dir / f"{dataset}_{suffix}").unlink(missing_ok=True)


def validate_checkv_fast_experiment_manifests(config: dict[str, Any], experiment: str | None = None) -> dict[str, str]:
    """Fail fast if minimap2/CNN positive train sets or truth files diverge."""
    viruses = _read_csv(_metadata_output_path(config, "human_viruses_csv", "human_infecting_viruses_curated.csv"))
    selected_path = _metadata_output_path(config, "selected_genomes_csv", "checkv_ani_selected_genomes.csv")
    selected = _read_csv(selected_path) if selected_path.exists() else []
    if experiment:
        experiments = [experiment]
    elif config.get("species_out"):
        experiments = [_species_out_experiment_id(config)]
    else:
        experiments = ["ani_checkv_fast"]
    families = _family_out_families(config)
    if experiment is None:
        experiments.extend(f"family_out_{family}" for family in families if _family_index_fasta(config, family).exists())
        if config.get("species_out") and (Path(config["paths"]["index_fasta_dir"]) / "viral_human_train_matched.fa").exists():
            experiments.append(_species_out_experiment_id(config))
    rows = []
    for exp in experiments:
        expected = _expected_positive_train_accessions(config, viruses, selected, exp)
        fasta = _minimap2_index_fasta_for_experiment(config, exp)
        if not fasta.exists():
            raise RuntimeError(f"Missing minimap2 index FASTA for {exp}: {fasta}")
        fasta_accessions = _fasta_accessions(fasta)
        if fasta_accessions != expected:
            raise RuntimeError(
                f"Fairness check failed for {exp}: minimap2 FASTA has {len(fasta_accessions)} accessions, "
                f"expected {len(expected)}. Missing={sorted(expected - fasta_accessions)[:10]} "
                f"extra={sorted(fasta_accessions - expected)[:10]}"
            )
        cnn_manifest = _cnn_train_manifest_for_experiment(config, exp)
        if cnn_manifest.exists():
            positive = _positive_manifest_accessions(cnn_manifest)
            if positive != expected:
                raise RuntimeError(
                    f"Fairness check failed for {exp}: CNN positive train manifest differs from minimap2 index. "
                    f"Missing={sorted(expected - positive)[:10]} extra={sorted(positive - expected)[:10]}"
                )
        validation_truth, test_truth = _truth_paths_for_experiment(config, exp)
        for path in [validation_truth, test_truth]:
            if path and not path.exists():
                raise RuntimeError(f"Missing truth file for {exp}: {path}")
        rows.append({"experiment": exp, "positive_train_accessions": len(expected), "minimap2_index_fasta": str(fasta), "cnn_train_manifest": str(cnn_manifest)})
    out = Path(config["paths"]["metadata_dir"]) / "checkv_fast_manifest_validation.tsv"
    write_tsv(out, rows, ["experiment", "positive_train_accessions", "minimap2_index_fasta", "cnn_train_manifest"])
    return {"manifest_validation": str(out)}


def tune_minimap2_checkv_fast(config: dict[str, Any]) -> dict[str, str]:
    require_tools(_as_characterization_config(config), ["minimap2"])
    results_dir = ensure_dir(Path(config["paths"]["results_dir"]))
    tuning_dir = ensure_dir(results_dir / "tuning")
    query_truth = _load_checkv_tuning_truth(config)
    query_fasta = tuning_dir / "validation_checkv_fast_tuning_queries.fasta"
    _write_truth_fasta(query_fasta, query_truth)
    rows: list[dict[str, Any]] = []
    total = len(checkv_minimap2_index_specs(config)) * len(config["minimap2"]["k_values"]) * len(config["minimap2"]["w_values"])
    index = 0
    for spec in checkv_minimap2_index_specs(config):
        source_fasta = Path(config["paths"]["index_fasta_dir"]) / spec["fasta_name"]
        for k in config["minimap2"]["k_values"]:
            for w in config["minimap2"]["w_values"]:
                index += 1
                print(f"[checkv-fast tuning {index}/{total}] {spec['index_variant']} preset={spec['preset']} k={k} w={w}", flush=True)
                index_path = Path(config["paths"]["index_dir"]) / "tuning" / f"{spec['index_variant']}_k{k}_w{w}.mmi"
                if _minimap2_index_needs_rebuild(source_fasta, index_path):
                    build_index(config["tools"].get("minimap2", "minimap2"), source_fasta, index_path, preset=spec["preset"], k=int(k), w=int(w))
                paf_path = tuning_dir / f"{spec['index_variant']}_k{k}_w{w}.paf"
                seconds = run_mapping(config["tools"].get("minimap2", "minimap2"), spec["preset"], int(config["minimap2"]["threads"]), index_path, query_fasta, paf_path)
                print(f"  mapped tuning reads in {seconds:.2f}s -> {paf_path}", flush=True)
                best = parse_paf_best(paf_path)
                for mapq in config["minimap2"]["mapq_thresholds"]:
                    metrics = _binary_metrics(query_truth, best, int(mapq))
                    rows.append({"preset": spec["preset"], "base_index_variant": spec["base_index_variant"], "index_variant": spec["index_variant"], "k": k, "w": w, "mapq_threshold": mapq, **metrics})
    tuning_path = results_dir / "minimap2_tuning_results.csv"
    _write_csv(tuning_path, rows, ["preset", "base_index_variant", "index_variant", "k", "w", "mapq_threshold", "viral_recall", "background_rejection", "score", "n_viral", "n_background"])
    outputs = {"tuning_results": str(tuning_path)}
    for suffix, min_rejection in _minimap2_threshold_policy_specs(config):
        policy_config = _config_with_minimap2_background_rejection(config, min_rejection)
        selected_rows = [_select_minimap2_params(policy_config, rows, spec["index_variant"]) for spec in checkv_minimap2_index_specs(config)]
        selected_path = _selected_params_path(results_dir, suffix)
        _write_csv(selected_path, selected_rows, ["preset", "base_index_variant", "index_variant", "k", "w", "mapq_threshold", "viral_recall", "background_rejection", "score", "selection_rule"])
        outputs[f"selected_params{_output_key_suffix(suffix)}"] = str(selected_path)
    return outputs


def run_minimap2_checkv_fast(config: dict[str, Any]) -> dict[str, str]:
    require_tools(_as_characterization_config(config), ["minimap2"])
    results_dir = ensure_dir(Path(config["paths"]["results_dir"]))
    pred_dir = ensure_dir(results_dir / "predictions")
    paf_dir = ensure_dir(results_dir / "paf")
    selected_by_policy = _load_selected_params_by_policy(config, results_dir)
    datasets = {
        "viral_test_fast": (Path(config["paths"]["reads_dir"]) / "viral_test_fast_truth.csv", Path(config["paths"]["reads_dir"]) / "viral_test_fast_prefixes.fasta"),
        "negative_test_fast": (Path(config["paths"]["reads_dir"]) / "negative_test_fast_truth.csv", Path(config["paths"]["reads_dir"]) / "negative_test_fast_prefixes.fasta"),
        "wastewater_mixture_fast": (Path(config["paths"]["reads_dir"]) / "wastewater_mixture_fast_truth.csv", Path(config["paths"]["reads_dir"]) / "wastewater_mixture_fast_prefixes.fasta"),
    }
    return _run_minimap2_for_datasets(config, checkv_minimap2_index_specs(config), selected_by_policy, datasets, pred_dir, paf_dir, results_dir)


def evaluate_minimap2_checkv_fast(config: dict[str, Any], plot: bool = False) -> dict[str, str]:
    return _evaluate_checkv_predictions(config, Path(config["paths"]["results_dir"]) / "predictions", Path(config["paths"]["results_dir"]), plot=plot)


def prepare_minimap2_checkv_fast_family_out(config: dict[str, Any]) -> dict[str, str]:
    viruses = _read_csv(_metadata_output_path(config, "human_viruses_csv", "human_infecting_viruses_curated.csv"))
    selected = _read_csv(_metadata_output_path(config, "selected_genomes_csv", "checkv_ani_selected_genomes.csv"))
    outputs: dict[str, str] = {}
    for family in _family_out_families(config):
        train_rows = _family_out_train_rows(viruses, selected, family)
        test_rows = _family_out_test_rows(config, viruses, family)
        fasta = _family_index_fasta(config, family)
        _write_virus_fasta(fasta, train_rows)
        _write_family_positive_manifest(config, family, train_rows)
        family_reads_dir = ensure_dir(_family_reads_dir(config, family))
        truth, prefixes = _generate_fast_truth_and_prefixes(config, test_rows, CHECKV_FAST_FAMILY_DATASET, family_reads_dir, viral=True)
        _write_family_experiment_manifest(config, family, train_rows, selected, truth)
        outputs[f"{family}_index_fasta"] = str(fasta)
        outputs[f"{family}_truth"] = str(truth)
        outputs[f"{family}_prefixes"] = str(prefixes)
    return outputs


def run_minimap2_checkv_fast_family_out(config: dict[str, Any]) -> dict[str, str]:
    require_tools(_as_characterization_config(config), ["minimap2"])
    results_dir = ensure_dir(Path(config["paths"]["results_dir"]))
    pred_dir = ensure_dir(results_dir / "predictions" / "family_out")
    paf_dir = ensure_dir(results_dir / "paf" / "family_out")
    selected_by_policy = _load_selected_params_by_policy(config, results_dir)
    outputs: dict[str, str] = {}
    for family in _family_out_families(config):
        specs = checkv_family_minimap2_index_specs(config, family)
        datasets = {
            f"family_out_{family}_fast": (
                _family_reads_dir(config, family) / f"{CHECKV_FAST_FAMILY_DATASET}_truth.csv",
                _family_reads_dir(config, family) / f"{CHECKV_FAST_FAMILY_DATASET}_prefixes.fasta",
            )
        }
        outputs.update(_run_minimap2_for_datasets(config, specs, selected_by_policy, datasets, pred_dir, paf_dir, results_dir, speed_prefix=f"family_out_{family}"))
    return outputs


def evaluate_minimap2_checkv_fast_family_out(config: dict[str, Any], plot: bool = False) -> dict[str, str]:
    rows = []
    pred_dir = Path(config["paths"]["results_dir"]) / "predictions" / "family_out"
    for path in sorted(pred_dir.glob("*_predictions*.tsv")):
        rows.extend(read_tsv(path))
    if not rows:
        raise RuntimeError(f"No family-out minimap2 predictions found under {pred_dir}.")
    recall = _family_out_recall_rows(rows)
    results_dir = ensure_dir(Path(config["paths"]["results_dir"]))
    recall_path = results_dir / "family_out_recall_by_family.csv"
    prefix_path = results_dir / "family_out_recall_by_prefix.csv"
    _write_csv(recall_path, recall, ["method", "family", "prefix_length", "n", "viral_recall"])
    _write_csv(prefix_path, recall, ["method", "family", "prefix_length", "n", "viral_recall"])
    outputs = {"family_out_recall_by_family": str(recall_path), "family_out_recall_by_prefix": str(prefix_path)}
    if plot:
        outputs["fig_family_out_minimap2_recall"] = str(_plot_family_out_recall(config, recall, "fig_family_out_minimap2_recall.png"))
    return outputs


def prepare_checkv_fast_species_out(config: dict[str, Any], workers: int | None = None, force: bool = False) -> dict[str, str]:
    _ensure_checkv_fast_dirs(config)
    viruses = _read_csv(_metadata_output_path(config, "human_viruses_csv", "human_infecting_viruses_curated.csv"))
    species = _species_out_value(config)
    species_rows, validation_rows, test_rows = _species_out_rows(config, viruses)
    held = {row["accession"] for row in species_rows}
    train_rows = [row for row in viruses if row.get("accession") not in held]
    if not validation_rows:
        raise RuntimeError(f"No species-out validation rows for {species}.")
    if not test_rows:
        raise RuntimeError(f"No species-out test rows for {species}.")
    reads_dir = ensure_dir(config["paths"]["reads_dir"])
    if force:
        for dataset in ["viral_validation_fast", "viral_test_fast"]:
            _unlink_fast_dataset(reads_dir, dataset)
    index_fasta = Path(config["paths"]["index_fasta_dir"]) / "viral_human_train_matched.fa"
    _write_virus_fasta(index_fasta, train_rows)
    _write_virus_fasta(Path(config["paths"]["index_fasta_dir"]) / "viral_human_minus_test.fa", train_rows)
    _write_species_positive_manifest(config, train_rows)
    val_truth, val_prefixes = _generate_fast_truth_and_prefixes(
        config,
        [_species_truth_row(row, "species_out_validation") for row in validation_rows],
        "viral_validation_fast",
        reads_dir,
        viral=True,
    )
    test_truth, test_prefixes = _generate_fast_truth_and_prefixes(
        config,
        [_species_truth_row(row, "species_out_test") for row in test_rows],
        "viral_test_fast",
        reads_dir,
        viral=True,
    )
    copied = _copy_species_out_negative_reads(config, force=force)
    _write_species_experiment_manifest(config, train_rows, validation_rows, test_rows, val_truth, test_truth)
    outputs = {
        "species_out_index_fasta": str(index_fasta),
        "species_out_validation_truth": str(val_truth),
        "species_out_validation_prefixes": str(val_prefixes),
        "species_out_test_truth": str(test_truth),
        "species_out_test_prefixes": str(test_prefixes),
        "species_out_positive_manifest": str(_species_positive_manifest_path(config)),
    }
    outputs.update(copied)
    return outputs


def run_minimap2_checkv_fast_species_out(config: dict[str, Any]) -> dict[str, str]:
    return run_minimap2_checkv_fast(config)


def evaluate_minimap2_checkv_fast_species_out(config: dict[str, Any], plot: bool = False) -> dict[str, str]:
    outputs = evaluate_minimap2_checkv_fast(config, plot=False)
    results_dir = ensure_dir(Path(config["paths"]["results_dir"]))
    rows = _speciesout_minimap2_comparison_rows(config)
    if rows:
        recall_rows = [row for row in rows if row["metric"] == "viral_recall"]
        rejection_rows = [row for row in rows if row["metric"] == "background_rejection"]
        recall_path = results_dir / "species_out_minimap2_recall_by_prefix.csv"
        rejection_path = results_dir / "species_out_minimap2_background_rejection_by_prefix.csv"
        _write_csv(recall_path, recall_rows, ["method", "dataset", "metric", "prefix_length", "n", "value"])
        _write_csv(rejection_path, rejection_rows, ["method", "dataset", "metric", "prefix_length", "n", "value"])
        outputs["species_out_minimap2_recall_by_prefix"] = str(recall_path)
        outputs["species_out_minimap2_background_rejection_by_prefix"] = str(rejection_path)
        if plot:
            outputs["fig_species_out_minimap2"] = str(_plot_speciesout_comparison({"paths": {"results_dir": str(results_dir)}, "comparison": {"results_dir": str(results_dir)}}, rows))
    return outputs


def compare_checkv_fast_speciesout_cnn_minimap2(
    config: dict[str, Any],
    ml_config: dict[str, Any],
    plot: bool = False,
) -> dict[str, str]:
    results_dir = ensure_dir(Path(config.get("comparison", {}).get("results_dir", "results/ml_speciesout_checkv_fast_comparison")))
    rows = _speciesout_minimap2_comparison_rows(config)
    rows.extend(_speciesout_cnn_comparison_rows(ml_config))
    if not rows:
        raise RuntimeError("No species-out minimap2/CNN prediction rows were found for comparison.")
    recall_rows = [row for row in rows if row["metric"] == "viral_recall"]
    rejection_rows = [row for row in rows if row["metric"] == "background_rejection"]
    summary_path = results_dir / "species_out_minimap2_vs_cnn_summary.csv"
    recall_path = results_dir / "species_out_recall_by_prefix.csv"
    rejection_path = results_dir / "species_out_background_rejection_by_prefix.csv"
    _write_csv(summary_path, rows, ["method", "dataset", "metric", "prefix_length", "n", "value"])
    _write_csv(recall_path, recall_rows, ["method", "dataset", "metric", "prefix_length", "n", "value"])
    _write_csv(rejection_path, rejection_rows, ["method", "dataset", "metric", "prefix_length", "n", "value"])
    outputs = {
        "species_out_summary": str(summary_path),
        "species_out_recall_by_prefix": str(recall_path),
        "species_out_background_rejection_by_prefix": str(rejection_path),
    }
    if plot:
        outputs["fig_species_out_minimap2_vs_cnn"] = str(_plot_speciesout_comparison(config, rows))
    return outputs


def compare_checkv_fast_cnn_minimap2_many(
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
    return compare_ani_fast_cnn_minimap2_many(
        config,
        ml_configs,
        checkpoints=checkpoints,
        plot=plot,
        device=device,
        batch_size=batch_size,
        reuse_ml_predictions=reuse_ml_predictions,
        include_hybrid=include_hybrid,
        hybrid_index_variants=hybrid_index_variants,
        paper_prefix_lengths=paper_prefix_lengths,
    )


def compare_checkv_fast_familyout_cnn_minimap2(
    config: dict[str, Any],
    family_ml_config_dir: str | Path,
    plot: bool = False,
    family_ml_config_paths: list[str | Path] | None = None,
) -> dict[str, str]:
    results_dir = ensure_dir(Path(config.get("comparison", {}).get("results_dir", "results/ml_ani_checkv_fast_comparison")))
    rows: list[dict[str, Any]] = []
    mm_path = Path(config["paths"]["results_dir"]) / "family_out_recall_by_family.csv"
    if mm_path.exists():
        rows.extend(_read_csv(mm_path))
    for family, cfg_path in _family_out_ml_config_paths(config, family_ml_config_dir, family_ml_config_paths):
        ml_config = load_config(cfg_path)
        model = ml_config["model"]["name"]
        family = _family_from_ml_config(ml_config) or family
        pred_path = Path(ml_config["outputs"]["root"]) / "predictions" / f"{CHECKV_FAST_FAMILY_DATASET}_{model}_predictions.tsv"
        if not pred_path.exists():
            continue
        for key, group in _group(read_tsv(pred_path), ["prefix_length"] ).items():
            recall = sum(int(row["decision"]) for row in group) / len(group) if group else 0.0
            rows.append({"method": model, "family": family, "prefix_length": key[0], "n": len(group), "viral_recall": f"{recall:.6f}"})
    out = results_dir / "family_out_recall_minimap2_vs_cnn.csv"
    _write_csv(out, rows, ["method", "family", "prefix_length", "n", "viral_recall"])
    outputs = {"family_out_recall_comparison": str(out)}
    if plot:
        outputs["fig5_family_out_recall_minimap2_vs_cnn"] = str(_plot_family_out_recall({"paths": {"results_dir": str(results_dir)}}, rows, "fig5_family_out_recall_minimap2_vs_cnn.png"))
    return outputs


def _family_out_ml_config_paths(
    config: dict[str, Any],
    family_ml_config_dir: str | Path,
    family_ml_config_paths: list[str | Path] | None,
) -> list[tuple[str, Path]]:
    if family_ml_config_paths:
        paths = [Path(path) for path in family_ml_config_paths]
        return [(_family_from_ml_config(load_config(path)) or _family_from_config_path(path), path) for path in paths if path.exists()]
    family_config_dir = Path(family_ml_config_dir)
    pairs: list[tuple[str, Path]] = []
    for family in _family_out_families(config):
        cfg_path = family_config_dir / f"train_ani_dna_protein_cnn_oe_checkv_fast_familyout_{family}.yaml"
        if cfg_path.exists():
            pairs.append((family, cfg_path))
    return pairs


def _family_from_ml_config(ml_config: dict[str, Any]) -> str:
    value = ml_config.get("data", {}).get("taxonomic_holdout", {}).get("test_value", "")
    return str(value) if value else ""


def _family_from_config_path(path: str | Path) -> str:
    name = Path(path).stem
    prefix = "train_ani_dna_protein_cnn_oe_checkv_fast_familyout_"
    if name.startswith(prefix):
        family = name[len(prefix) :].split("_1gpu_", 1)[0]
        return family
    return ""


def checkv_minimap2_index_specs(config: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {
            "preset": preset,
            "base_index_variant": CHECKV_FAST_INDEX_VARIANT,
            "index_variant": _checkv_minimap2_method_label(config, preset, CHECKV_FAST_INDEX_VARIANT),
            "fasta_name": "viral_human_train_matched.fa",
        }
        for preset in minimap2_fast_presets(config)
    ]


def checkv_family_minimap2_index_specs(config: dict[str, Any], family: str) -> list[dict[str, str]]:
    safe = _safe_family(family)
    return [
        {
            "preset": preset,
            "base_index_variant": f"family_out_{safe}",
            "index_variant": _checkv_minimap2_method_label(config, preset, f"family_out_{safe}"),
            "fasta_name": f"family_out/{family}/viral_train_minus_{family}.fa",
        }
        for preset in minimap2_fast_presets(config)
    ]


def _checkv_minimap2_method_label(config: dict[str, Any], preset: str, index_variant: str) -> str:
    if bool(config.get("minimap2", {}).get("include_preset_in_label", False)) or len(minimap2_fast_presets(config)) > 1:
        return f"{_preset_label(preset)}_{index_variant}"
    return index_variant


def _ensure_checkv_fast_dirs(config: dict[str, Any]) -> None:
    for key in ["root", "metadata_dir", "reads_dir", "index_fasta_dir", "index_dir", "cache_dir", "results_dir"]:
        if key in config.get("paths", {}):
            ensure_dir(config["paths"][key])


def _clear_checkv_fast_prepare_outputs(config: dict[str, Any]) -> None:
    """Remove generated curation outputs so script 45 can regenerate cleanly."""
    for path in [
        _metadata_output_path(config, "human_viruses_csv", "human_infecting_viruses_curated.csv"),
        Path(config["paths"]["metadata_dir"]) / "human_infecting_viruses_excluded_audit.csv",
        _metadata_output_path(config, "split_assignments", "checkv_fast_split_assignments.tsv"),
        _metadata_output_path(config, "negative_genomes", "checkv_fast_negative_genomes.tsv"),
    ]:
        path.unlink(missing_ok=True)
    fasta_dir = _checkv_fasta_dir(config)
    if fasta_dir.exists():
        shutil.rmtree(fasta_dir)


def _curated_metadata_row(config: dict[str, Any], raw: dict[str, str], sequence: str, host_text: str) -> dict[str, Any]:
    accession = normalize_accession(raw.get("Accession", raw.get("accession", "")))
    return {
        "accession": accession,
        "sequence_id": accession,
        "species": raw.get("Species") or raw.get("Organism_Name") or "unknown",
        "genus": raw.get("Genus") or "unknown",
        "family": raw.get("Family") or "unknown",
        "host": host_text,
        "molecule_type": raw.get("Molecule_type", ""),
        "length": len(sequence) if sequence else raw.get("Length", ""),
        "fasta_path": str(config["inputs"]["refseq_viral_fasta"]),
        "organism_name": raw.get("Organism_Name", ""),
        "genbank_title": raw.get("GenBank_Title", ""),
        "virus_host_lineage": host_text,
        "source_class": "target_viral",
    }


def _is_phage_like_target(row: dict[str, Any]) -> bool:
    if is_phage_row(row):
        return True
    text = " ".join(
        str(row.get(key, ""))
        for key in ["species", "genus", "family", "host", "organism_name", "genbank_title", "virus_host_lineage"]
    ).lower()
    terms = ["phage", "bacteriophage", "caudoviricetes", "duplodnaviria", "uroviricota", "crassvirales"]
    return any(term in text for term in terms)


def _is_plant_virus_like_target(row: dict[str, Any]) -> bool:
    """Target-positive curation plant filter.

    The generic negative-pool helper intentionally scans broad text, but that is
    too aggressive here: short plant terms such as "rice" can appear inside
    viral taxonomy class names, e.g. "Pharingeaviricetes". Use word-aware
    matching and avoid arbitrary human host lineage text for target positives.
    """
    exact_terms = {
        "plant",
        "plants",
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
        "zea",
    }
    viral_family_or_genus_terms = {
        "alphaflexiviridae",
        "betaflexiviridae",
        "bromoviridae",
        "closteroviridae",
        "geminiviridae",
        "luteoviridae",
        "potyviridae",
        "tobamovirus",
        "tombusviridae",
        "virgaviridae",
    }
    target_text = " ".join(
        str(row.get(key, ""))
        for key in ["species", "genus", "family", "organism_name", "genbank_title"]
    ).lower()
    host_text = str(row.get("host", "")).lower()
    if any(term in target_text for term in viral_family_or_genus_terms):
        return True
    return any(_contains_word(target_text, term) or _contains_word(host_text, term) for term in exact_terms)


def _contains_word(text: str, term: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(term.lower())}(?![a-z0-9])", text.lower()) is not None


def _virus_host_text_by_accession(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out: dict[str, list[str]] = defaultdict(list)
    with open(path, "r", encoding="utf-8", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        delimiter = "\t" if sample.count("\t") >= sample.count(",") else ","
        for row in csv.DictReader(handle, delimiter=delimiter):
            accessions = []
            for key, value in row.items():
                if "accession" in key.lower() or key.lower() in {"refseq id", "refseq ids"}:
                    accessions.extend(str(value or "").replace(",", " ").replace(";", " ").split())
            text = " ".join(str(value) for value in row.values())
            for accession in accessions:
                out[normalize_accession(accession)].append(text)
    return {accession: " ".join(values) for accession, values in out.items()}


def _checkv_fasta_dir(config: dict[str, Any]) -> Path:
    return ensure_dir(config["paths"].get("checkv_fasta_dir", Path(config["paths"]["root"]) / "checkv_genome_fastas"))


def _checkv_ani_dir(config: dict[str, Any]) -> Path:
    return Path(config["paths"].get("checkv_ani_dir", Path(config["paths"]["root"]) / "checkv_ani_allvsall"))


def _write_checkv_per_genome_fastas(config: dict[str, Any], viruses: list[dict[str, Any]], fasta_dir: Path) -> None:
    wanted = {row["accession"] for row in viruses}
    written = 0
    for record in iter_fasta(config["inputs"]["refseq_viral_fasta"]):
        accession = normalize_accession(record.record_id)
        if accession not in wanted:
            continue
        path = fasta_dir / f"{accession}.fasta"
        if not path.exists():
            write_fasta(path, [(accession, record.sequence)])
        written += 1
    missing = wanted - {path.stem for path in fasta_dir.glob("*.fasta")}
    if missing:
        raise RuntimeError(f"Missing per-genome FASTAs for {len(missing)} curated viruses, e.g. {sorted(missing)[:5]}")
    print(f"[checkv-fast] per-genome FASTAs ready: {written} in {fasta_dir}", flush=True)


def _build_checkv_blast_db(config: dict[str, Any], human_csv: Path, fasta_dir: Path, outdir: Path) -> list[str]:
    """Pure-Python replacement for scripts/ani_checkv/01_* to avoid pandas ABI issues."""
    rows = _read_csv(human_csv)
    accessions = sorted({normalize_accession(row.get("accession", "")) for row in rows if row.get("accession")})
    if not accessions:
        raise RuntimeError(f"No accessions found in {human_csv}")
    combined = outdir / "training_genomes_combined.fasta"
    missing: list[str] = []
    written = 0
    if not combined.exists():
        print(f"[checkv-fast ANI 1/3] Combining {len(accessions)} per-genome FASTAs -> {combined}", flush=True)
        with open(combined, "w", encoding="utf-8") as out_handle:
            for idx, accession in enumerate(accessions, start=1):
                if idx == 1 or idx % 500 == 0 or idx == len(accessions):
                    print(f"  combining FASTAs: {idx}/{len(accessions)}", flush=True)
                fasta = fasta_dir / f"{accession}.fasta"
                if not fasta.exists():
                    missing.append(accession)
                    continue
                with open(fasta, "r", encoding="utf-8") as in_handle:
                    shutil.copyfileobj(in_handle, out_handle)
                written += 1
    else:
        print(f"[checkv-fast ANI 1/3] Using existing combined FASTA: {combined}", flush=True)
        written = sum(1 for accession in accessions if (fasta_dir / f"{accession}.fasta").exists())
        missing = [accession for accession in accessions if not (fasta_dir / f"{accession}.fasta").exists()]
    if missing:
        missing_path = outdir / "missing_accessions.txt"
        missing_path.write_text("\n".join(missing) + "\n", encoding="utf-8")
        print(f"  missing per-genome FASTAs: {len(missing)} -> {missing_path}", flush=True)
    acc_list = outdir / "accession_list.txt"
    acc_list.write_text("\n".join(accession for accession in accessions if (fasta_dir / f"{accession}.fasta").exists()) + "\n", encoding="utf-8")
    db_dir = ensure_dir(outdir / "blastdb")
    db_prefix = db_dir / "training_db"
    db_markers = [db_prefix.with_suffix(suffix) for suffix in [".nsq", ".ndb"]]
    if not any(path.exists() for path in db_markers):
        print(f"[checkv-fast ANI 1/3] Building BLAST DB for {written} genomes -> {db_prefix}", flush=True)
        subprocess.run(
            [
                config["tools"].get("makeblastdb", "makeblastdb"),
                "-in",
                str(combined),
                "-dbtype",
                "nucl",
                "-out",
                str(db_prefix),
                "-parse_seqids",
            ],
            check=True,
            env=tool_env(_as_characterization_config(config)),
        )
    else:
        print(f"[checkv-fast ANI 1/3] Using existing BLAST DB: {db_prefix}", flush=True)
    return [accession for accession in accessions if (fasta_dir / f"{accession}.fasta").exists()]


def _run_checkv_blast_chunks(config: dict[str, Any], fasta_dir: Path, outdir: Path, accessions: list[str], workers: int) -> Path:
    """Pure-Python replacement for scripts/ani_checkv/02_* with progress logging."""
    merged = outdir / "allvsall_blast_merged.tsv"
    if merged.exists():
        print(f"[checkv-fast ANI 2/3] Using existing merged BLAST output: {merged}", flush=True)
        return merged
    threads_per_job = 4 if workers >= 16 else 2 if workers >= 4 else 1
    parallel_jobs = max(1, workers // threads_per_job)
    chunk_dir = ensure_dir(outdir / "query_chunks")
    blast_dir = ensure_dir(outdir / "blast_chunks")
    print(
        f"[checkv-fast ANI 2/3] Running BLAST: {parallel_jobs} jobs x {threads_per_job} threads/job "
        f"(total workers={workers})",
        flush=True,
    )
    chunk_paths = _write_round_robin_blast_chunks(fasta_dir, accessions, parallel_jobs, chunk_dir)
    if not chunk_paths:
        raise RuntimeError(f"No BLAST query chunks were written from {fasta_dir}")
    db_prefix = outdir / "blastdb" / "training_db"
    task = str(config.get("ani", {}).get("blast_task", "blastn"))
    evalue = str(config.get("ani", {}).get("blast_evalue", 1e-3))
    blastn = config["tools"].get("blastn", "blastn")
    env = tool_env(_as_characterization_config(config))
    started = time.perf_counter()
    results: list[Path] = []
    with ThreadPoolExecutor(max_workers=parallel_jobs) as executor:
        future_by_chunk = {
            executor.submit(_run_one_blast_chunk, blastn, chunk, db_prefix, blast_dir, task, threads_per_job, evalue, env): chunk
            for chunk in chunk_paths
        }
        for done, future in enumerate(as_completed(future_by_chunk), start=1):
            chunk = future_by_chunk[future]
            try:
                out_path, seconds = future.result()
                results.append(out_path)
                size_mb = out_path.stat().st_size / (1024 * 1024) if out_path.exists() else 0.0
                elapsed = time.perf_counter() - started
                eta = (elapsed / done) * (len(chunk_paths) - done) if done else 0.0
                print(
                    f"  [{done}/{len(chunk_paths)}] {chunk.name} done in {_fmt_seconds(seconds)} "
                    f"({size_mb:.1f} MB); elapsed={_fmt_seconds(elapsed)} ETA={_fmt_seconds(eta)}",
                    flush=True,
                )
            except Exception as exc:
                raise RuntimeError(f"BLAST chunk failed for {chunk}: {exc}") from exc
    print(f"[checkv-fast ANI 2/3] Merging {len(results)} BLAST chunks -> {merged}", flush=True)
    total_lines = 0
    with open(merged, "w", encoding="utf-8") as out_handle:
        for path in sorted(results):
            if not path.exists() or path.stat().st_size == 0:
                continue
            with open(path, "r", encoding="utf-8") as in_handle:
                for line in in_handle:
                    out_handle.write(line)
                    total_lines += 1
    print(f"  merged BLAST alignments: {total_lines}", flush=True)
    return merged


def _write_round_robin_blast_chunks(fasta_dir: Path, accessions: list[str], num_chunks: int, chunk_dir: Path) -> list[Path]:
    handles = []
    paths = []
    for idx in range(num_chunks):
        path = chunk_dir / f"chunk_{idx:04d}.fasta"
        paths.append(path)
        handles.append(open(path, "w", encoding="utf-8"))
    try:
        for idx, accession in enumerate(accessions):
            fasta = fasta_dir / f"{accession}.fasta"
            if not fasta.exists():
                continue
            with open(fasta, "r", encoding="utf-8") as in_handle:
                shutil.copyfileobj(in_handle, handles[idx % num_chunks])
    finally:
        for handle in handles:
            handle.close()
    final_paths = []
    for path in paths:
        if path.stat().st_size > 0:
            final_paths.append(path)
        else:
            path.unlink(missing_ok=True)
    return final_paths


def _run_one_blast_chunk(
    blastn: str,
    chunk: Path,
    db_prefix: Path,
    blast_dir: Path,
    task: str,
    threads: int,
    evalue: str,
    env: dict[str, str],
) -> tuple[Path, float]:
    out = blast_dir / f"{chunk.stem}_blast.tsv"
    if out.exists():
        return out, 0.0
    started = time.perf_counter()
    subprocess.run(
        [
            blastn,
            "-query",
            str(chunk),
            "-db",
            str(db_prefix),
            "-task",
            task,
            "-outfmt",
            "6 std qlen slen",
            "-max_target_seqs",
            "25000",
            "-evalue",
            evalue,
            "-num_threads",
            str(threads),
            "-out",
            str(out),
        ],
        check=True,
        env=env,
    )
    return out, time.perf_counter() - started


def _compute_checkv_pairwise_ani(config: dict[str, Any], outdir: Path, workers: int) -> Path:
    """Pure-Python replacement for scripts/ani_checkv/03_* and anicalc.py."""
    merged = outdir / "allvsall_blast_merged.tsv"
    if not merged.exists():
        raise RuntimeError(f"Missing merged BLAST output: {merged}")
    pairwise = outdir / "allvsall_ani_pairwise.tsv"
    if pairwise.exists():
        print(f"[checkv-fast ANI 3/3] Using existing pairwise ANI: {pairwise}", flush=True)
        return pairwise
    sorted_blast = outdir / "allvsall_blast_sorted.tsv"
    sort_cpus = min(max(1, int(workers)), 16)
    if not sorted_blast.exists():
        print(f"[checkv-fast ANI 3/3] Sorting BLAST output -> {sorted_blast}", flush=True)
        with open(sorted_blast, "w", encoding="utf-8") as out_handle:
            subprocess.run(
                ["sort", "-k1,1", "-k2,2", f"--parallel={sort_cpus}", "-S", "4G", str(merged)],
                stdout=out_handle,
                check=True,
            )
    raw = outdir / "allvsall_ani_raw.tsv"
    directional = outdir / "allvsall_ani_directional.tsv"
    print(f"[checkv-fast ANI 3/3] Computing ANI from sorted BLAST blocks", flush=True)
    directional_rows = _directional_ani_rows(sorted_blast)
    _write_tsv_rows(raw, directional_rows, ["qname", "tname", "num_alns", "pid", "qcov", "tcov"])
    no_self = [row for row in directional_rows if normalize_accession(row["qname"]) != normalize_accession(row["tname"])]
    _write_tsv_rows(directional, no_self, ["qname", "tname", "num_alns", "pid", "qcov", "tcov"])
    sym: dict[tuple[str, str], dict[str, Any]] = {}
    for row in no_self:
        q = normalize_accession(row["qname"])
        t = normalize_accession(row["tname"])
        key = tuple(sorted([q, t]))
        old = sym.get(key)
        if old is None or float(row["pid"]) > float(old["pid"]):
            sym[key] = {**row, "qname": q, "tname": t}
    rows = list(sym.values())
    _write_tsv_rows(pairwise, rows, ["qname", "tname", "num_alns", "pid", "qcov", "tcov"])
    print(f"  directional pairs: {len(no_self)}; unique pairs: {len(rows)} -> {pairwise}", flush=True)
    return pairwise


def _directional_ani_rows(sorted_blast: Path) -> list[dict[str, Any]]:
    rows = []
    with open(sorted_blast, "r", encoding="utf-8") as handle:
        for alignments in _yield_blast_alignment_blocks(handle):
            kept = _prune_blast_alignments(alignments)
            if not kept:
                continue
            ani = _compute_block_ani(kept)
            qcov, tcov = _compute_block_cov(kept)
            rows.append(
                {
                    "qname": kept[0]["qname"],
                    "tname": kept[0]["tname"],
                    "num_alns": len(kept),
                    "pid": f"{ani:.2f}",
                    "qcov": f"{qcov:.2f}",
                    "tcov": f"{tcov:.2f}",
                }
            )
    return rows


def _yield_blast_alignment_blocks(handle: Iterable[str]) -> Iterable[list[dict[str, Any]]]:
    key = None
    block: list[dict[str, Any]] = []
    for line in handle:
        if not line.strip():
            continue
        aln = _parse_blast_line(line)
        current = (aln["qname"], aln["tname"])
        if key is None:
            key = current
            block = [aln]
            continue
        if current == key:
            block.append(aln)
            continue
        yield block
        key = current
        block = [aln]
    if block:
        yield block


def _parse_blast_line(line: str) -> dict[str, Any]:
    parts = line.split()
    return {
        "qname": parts[0],
        "tname": parts[1],
        "pid": float(parts[2]),
        "len": float(parts[3]),
        "qcoords": sorted([int(parts[6]), int(parts[7])]),
        "tcoords": sorted([int(parts[8]), int(parts[9])]),
        "evalue": float(parts[-4]),
        "qlen": float(parts[-2]),
        "tlen": float(parts[-1]),
    }


def _prune_blast_alignments(alignments: list[dict[str, Any]], min_length: int = 0, max_evalue: float = 1e-3) -> list[dict[str, Any]]:
    kept = []
    covered = 0
    query_len = float(alignments[0]["qlen"])
    for aln in alignments:
        start, stop = aln["qcoords"]
        aln_len = stop - start + 1
        if aln_len < min_length or float(aln["evalue"]) > max_evalue:
            continue
        if covered >= query_len or aln_len + covered >= 1.10 * query_len:
            break
        kept.append(aln)
        covered += aln_len
    return kept


def _compute_block_ani(alignments: list[dict[str, Any]]) -> float:
    denom = sum(float(aln["len"]) for aln in alignments)
    return round(sum(float(aln["len"]) * float(aln["pid"]) for aln in alignments) / denom, 2) if denom else 0.0


def _compute_block_cov(alignments: list[dict[str, Any]]) -> tuple[float, float]:
    qcov = 100.0 * _merged_coord_len([aln["qcoords"] for aln in alignments]) / float(alignments[0]["qlen"])
    tcov = 100.0 * _merged_coord_len([aln["tcoords"] for aln in alignments]) / float(alignments[0]["tlen"])
    return round(qcov, 2), round(tcov, 2)


def _merged_coord_len(coords: list[list[int]]) -> int:
    if not coords:
        return 0
    merged = [list(coords[0])]
    for start, stop in sorted(coords)[1:]:
        if start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], stop)
        else:
            merged.append([start, stop])
    return sum(stop - start + 1 for start, stop in merged)


def _write_tsv_rows(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def _fmt_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}min"
    return f"{seconds / 3600:.1f}h"


def _read_checkv_pairwise(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            q = normalize_accession(row.get("qname", row.get("query", "")))
            t = normalize_accession(row.get("tname", row.get("target", "")))
            if not q or not t or q == t:
                continue
            try:
                rows.append({"qname": q, "tname": t, "pid": float(row.get("pid", row.get("ani", 0))), "qcov": float(row.get("qcov", 0)), "tcov": float(row.get("tcov", 0))})
            except ValueError:
                continue
    return rows


def _select_checkv_splits(config: dict[str, Any], viruses: list[dict[str, Any]], pairs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    bins = [[float(x[0]), float(x[1])] for x in config["ani"]["selection_bins"]]
    wanted_bins = [_bin_label(left, right) for left, right in bins]
    cov_min = float(config.get("ani", {}).get("cov_min", 50))
    test_target = int(config.get("ani", {}).get("test_genomes_per_bin", 5))
    val_target = int(config.get("ani", {}).get("validation_genomes_per_bin", 5))
    virus_rows = sorted(viruses, key=lambda row: row["accession"])
    all_accessions = {row["accession"] for row in virus_rows}
    neighbors_by_acc = _checkv_neighbor_hits_by_accession(pairs, cov_min)
    seed = int(config["project"].get("seed", 42))
    selected: list[dict[str, Any]] = []
    held_out: set[str] = set()
    reserved_train: set[str] = set()
    summary: list[dict[str, Any]] = []
    for bin_label in wanted_bins:
        for role, target in [("test", test_target), ("validation", val_target)]:
            candidates = _current_index_bin_candidates(virus_rows, neighbors_by_acc, all_accessions, held_out, reserved_train, bins, bin_label)
            chosen = _choose_checkv_candidates(candidates, target, seed, f"{bin_label}|{role}", held_out, reserved_train)
            for row in chosen:
                held_out.add(row["accession"])
                if row.get("nearest_index_accession"):
                    reserved_train.add(row["nearest_index_accession"])
                selected.append(
                    {
                        **{key: row.get(key, "") for key in _virus_fields()},
                        "role": role,
                        "selection_ani": f"{float(row['ani_to_nearest_index']):.4f}",
                        "selection_ani_bin": bin_label,
                        "nearest_neighbor_accession": row.get("nearest_neighbor_accession", ""),
                        "ani_to_nearest_index": f"{float(row['ani_to_nearest_index']):.4f}",
                        "ani_index_bin": row.get("ani_index_bin", ""),
                        "nearest_index_accession": row.get("nearest_index_accession", ""),
                    }
                )
            summary.append({"ani_bin": bin_label, "role": role, "candidates": len(candidates), "selected": len(chosen), "target": target, "deficit": max(0, target - len(chosen))})
    _assert_selected_index_neighbors_are_train(selected)
    return selected, summary


def _best_checkv_neighbors(pairs: list[dict[str, Any]], cov_min: float) -> dict[str, dict[str, Any]]:
    return {accession: hits[0] for accession, hits in _checkv_neighbor_hits_by_accession(pairs, cov_min).items() if hits}


def _checkv_neighbor_hits_by_accession(pairs: list[dict[str, Any]], cov_min: float) -> dict[str, list[dict[str, Any]]]:
    neighbors: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pairs:
        qcov = float(row["qcov"])
        tcov = float(row["tcov"])
        if qcov < cov_min or tcov < cov_min:
            continue
        ani = float(row["pid"])
        qname = row["qname"]
        tname = row["tname"]
        neighbors[qname].append({"accession": qname, "nearest_neighbor_accession": tname, "ani": ani, "qcov": qcov, "tcov": tcov})
        neighbors[tname].append({"accession": tname, "nearest_neighbor_accession": qname, "ani": ani, "qcov": tcov, "tcov": qcov})
    for hits in neighbors.values():
        hits.sort(key=lambda hit: (-float(hit["ani"]), str(hit["nearest_neighbor_accession"])))
    return neighbors


def _current_index_bin_candidates(
    virus_rows: list[dict[str, Any]],
    neighbors_by_acc: dict[str, list[dict[str, Any]]],
    all_accessions: set[str],
    held_out: set[str],
    reserved_train: set[str],
    bins: list[list[float]],
    bin_label: str,
) -> list[dict[str, Any]]:
    candidates = []
    for row in virus_rows:
        indexed = _row_with_current_index_hit(row, neighbors_by_acc, all_accessions, held_out, reserved_train, bins)
        if indexed and indexed["ani_index_bin"] == bin_label:
            candidates.append(indexed)
    return candidates


def _row_with_current_index_hit(
    row: dict[str, Any],
    neighbors_by_acc: dict[str, list[dict[str, Any]]],
    all_accessions: set[str],
    held_out: set[str],
    reserved_train: set[str],
    bins: list[list[float]],
) -> dict[str, Any] | None:
    accession = row["accession"]
    if accession in held_out or accession in reserved_train:
        return None
    train_accessions = all_accessions - held_out - {accession}
    hit = _nearest_checkv_index_hit(accession, neighbors_by_acc, train_accessions, bins)
    if hit is None:
        return None
    return {**row, **hit}


def _nearest_checkv_index_hit(
    accession: str,
    neighbors_by_acc: dict[str, list[dict[str, Any]]],
    train_accessions: set[str],
    bins: list[list[float]],
) -> dict[str, Any] | None:
    for hit in neighbors_by_acc.get(accession, []):
        nearest = hit["nearest_neighbor_accession"]
        if nearest not in train_accessions:
            continue
        ani = float(hit["ani"])
        return {
            "nearest_neighbor_accession": nearest,
            "nearest_index_accession": nearest,
            "ani_to_nearest_index": ani,
            "ani_index_bin": ani_selection_bin(ani, bins),
            "qcov": float(hit["qcov"]),
            "tcov": float(hit["tcov"]),
        }
    return None


def _assert_selected_index_neighbors_are_train(selected: list[dict[str, Any]]) -> None:
    selected_accessions = {row["accession"] for row in selected}
    bad = [
        (row["accession"], row.get("nearest_index_accession", ""))
        for row in selected
        if row.get("nearest_index_accession", "") in selected_accessions
    ]
    if bad:
        raise RuntimeError(f"Selected CheckV ANI rows use held-out genomes as nearest index neighbors: {bad[:5]}")


def _choose_checkv_candidates(
    candidates: list[dict[str, Any]],
    target: int,
    seed: int,
    salt: str,
    held_out: set[str],
    reserved_train: set[str],
) -> list[dict[str, Any]]:
    rng = random.Random(f"{seed}|{salt}")
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    selected: list[dict[str, Any]] = []
    local_held_out = set(held_out)
    local_reserved_train = set(reserved_train)
    seen_family: set[str] = set()
    seen_genus: set[str] = set()
    seen_species: set[str] = set()

    def eligible(row: dict[str, Any]) -> bool:
        acc = row["accession"]
        nn = row.get("nearest_index_accession", "")
        return bool(nn) and acc not in local_held_out and acc not in local_reserved_train and nn not in local_held_out

    for strict in [True, False]:
        for row in shuffled:
            if len(selected) >= target:
                break
            if row in selected or not eligible(row):
                continue
            if strict and row.get("family", "") in seen_family and row.get("genus", "") in seen_genus and row.get("species", "") in seen_species:
                continue
            selected.append(row)
            local_held_out.add(row["accession"])
            local_reserved_train.add(row.get("nearest_index_accession", ""))
            seen_family.add(row.get("family", ""))
            seen_genus.add(row.get("genus", ""))
            seen_species.add(row.get("species", ""))
        if len(selected) >= target:
            break
    return sorted(selected, key=lambda row: row["accession"])


def _write_train_matched_fastas(config: dict[str, Any], viruses: list[dict[str, Any]], selected: list[dict[str, Any]]) -> None:
    _write_index_fastas(config, viruses, selected)
    held = {row["accession"] for row in selected if row.get("role") in {"test", "validation"}}
    train_rows = [row for row in viruses if row["accession"] not in held]
    path = Path(config["paths"]["index_fasta_dir"]) / "viral_human_train_matched.fa"
    _write_virus_fasta(path, train_rows)
    # Keep the legacy fair FASTA name matched to CNN training in this namespace.
    _write_virus_fasta(Path(config["paths"]["index_fasta_dir"]) / "viral_human_minus_test.fa", train_rows)
    print(f"[checkv-fast] train-matched FASTA: {path} ({len(train_rows)} genomes)", flush=True)


def _write_base_cnn_positive_manifest(config: dict[str, Any], viruses: list[dict[str, Any]], selected: list[dict[str, Any]]) -> None:
    held = {row["accession"] for row in selected if row.get("role") in {"test", "validation"}}
    rows = [_positive_manifest_row(row) for row in viruses if row["accession"] not in held]
    path = Path(config["paths"]["root"]) / "ml" / "ani_checkv_fast" / "train_manifest.tsv"
    write_tsv(path, rows, _positive_manifest_fields())


def _write_experiment_manifest(config: dict[str, Any], viruses: list[dict[str, Any]], selected: list[dict[str, Any]]) -> None:
    test = {row["accession"] for row in selected if row.get("role") == "test"}
    val = {row["accession"] for row in selected if row.get("role") == "validation"}
    held = test | val
    negatives = read_tsv(_metadata_output_path(config, "split_assignments", "checkv_fast_split_assignments.tsv"))
    row = {
        "experiment_id": "ani_checkv_fast",
        "positive_train_accessions": _join_accessions(row["accession"] for row in viruses if row["accession"] not in held),
        "positive_validation_accessions": _join_accessions(val),
        "positive_test_accessions": _join_accessions(test),
        "negative_train_accessions": _join_accessions(row["accession"] for row in negatives if row.get("ml_split") == "train"),
        "negative_validation_accessions": _join_accessions(row["accession"] for row in negatives if row.get("ml_split") == "val"),
        "negative_test_accessions": _join_accessions(row["accession"] for row in negatives if row.get("ml_split") == "test"),
        "minimap2_index_fasta": str(Path(config["paths"]["index_fasta_dir"]) / "viral_human_train_matched.fa"),
        "cnn_train_manifest": str(Path(config["paths"]["root"]) / "ml" / "ani_checkv_fast" / "train_manifest.tsv"),
        "validation_truth": str(Path(config["paths"]["reads_dir"]) / "viral_validation_fast_truth.csv"),
        "test_truth": str(Path(config["paths"]["reads_dir"]) / "viral_test_fast_truth.csv"),
    }
    _append_or_replace_experiment_manifest(config, row)


def _append_or_replace_experiment_manifest(config: dict[str, Any], row: dict[str, Any]) -> None:
    path = _experiment_manifest_path(config)
    rows = []
    if path.exists():
        rows = [old for old in read_tsv(path) if old.get("experiment_id") != row["experiment_id"]]
    rows.append(row)
    write_tsv(path, rows, EXPERIMENT_MANIFEST_FIELDS)


def _experiment_manifest_path(config: dict[str, Any]) -> Path:
    return Path(config["paths"]["metadata_dir"]) / "checkv_fast_experiment_manifest.tsv"


def _load_checkv_tuning_truth(config: dict[str, Any]) -> list[dict[str, Any]]:
    reads_dir = Path(config["paths"]["reads_dir"])
    rows = _read_csv(reads_dir / "viral_validation_fast_truth.csv")
    neg = reads_dir / "negative_validation_fast_truth.csv"
    if neg.exists():
        rows.extend(_read_csv(neg))
    if not rows:
        raise RuntimeError("No CheckV FAST validation tuning reads found. Run script 48 first.")
    return rows


def _load_selected_params_by_policy(config: dict[str, Any], results_dir: Path) -> dict[str, dict[str, dict[str, str]]]:
    out = {}
    for suffix, _min_rejection in _minimap2_threshold_policy_specs(config):
        path = _selected_params_path(results_dir, suffix)
        if not path.exists():
            raise RuntimeError(f"Missing selected minimap2 params: {path}. Run script 50 first.")
        out[suffix] = {row["index_variant"]: row for row in _read_csv(path)}
    return out


def _run_minimap2_for_datasets(
    config: dict[str, Any],
    specs: list[dict[str, str]],
    selected_by_policy: dict[str, dict[str, dict[str, str]]],
    datasets: dict[str, tuple[Path, Path]],
    pred_dir: Path,
    paf_dir: Path,
    results_dir: Path,
    speed_prefix: str = "",
) -> dict[str, str]:
    outputs: dict[str, str] = {}
    speed_rows_by_suffix: dict[str, list[dict[str, Any]]] = {suffix: [] for suffix in selected_by_policy}
    for suffix, selected in selected_by_policy.items():
        for spec in specs:
            train_matched_key = (
                f"{_preset_label(spec['preset'])}_{CHECKV_FAST_INDEX_VARIANT}"
                if len(minimap2_fast_presets(config)) > 1
                else CHECKV_FAST_INDEX_VARIANT
            )
            params = selected.get(spec["index_variant"]) or selected.get(train_matched_key) or selected.get(CHECKV_FAST_INDEX_VARIANT)
            if not params:
                raise RuntimeError(f"Selected params missing for {spec['index_variant']}. Rerun script 50.")
            k, w, mapq = int(params["k"]), int(params["w"]), int(params["mapq_threshold"])
            source_fasta = Path(config["paths"]["index_fasta_dir"]) / spec["fasta_name"]
            index_path = Path(config["paths"]["index_dir"]) / f"{spec['index_variant']}_k{k}_w{w}.mmi"
            if _minimap2_index_needs_rebuild(source_fasta, index_path):
                build_index(config["tools"].get("minimap2", "minimap2"), source_fasta, index_path, preset=spec["preset"], k=k, w=w)
            for dataset, (truth_path, fasta_path) in datasets.items():
                if not truth_path.exists() or not fasta_path.exists():
                    print(f"Skipping missing CheckV FAST dataset {dataset}", flush=True)
                    continue
                truth_rows = _read_csv(truth_path)
                total_bases = sum(len(row.get("sequence", "")) for row in truth_rows)
                print(f"[checkv-fast mapping] {spec['index_variant']}/{dataset}: {len(truth_rows)} prefixes", flush=True)
                paf_path = _final_paf_path(paf_dir, spec["index_variant"], dataset, suffix, k, w)
                seconds = run_mapping(config["tools"].get("minimap2", "minimap2"), spec["preset"], int(config["minimap2"]["threads"]), index_path, fasta_path, paf_path)
                best = parse_paf_best(paf_path)
                speed_rows_by_suffix[suffix].append(_mapping_speed_row(spec["index_variant"], dataset, k, w, mapq, len(truth_rows), total_bases, seconds))
                pred_path = pred_dir / f"{spec['index_variant']}_{dataset}_predictions{_policy_file_suffix(suffix)}.tsv"
                write_tsv(pred_path, _prediction_rows(truth_rows, best, spec["index_variant"], k, w, mapq), ANI_BENCHMARK_PREDICTION_COLUMNS)
                outputs[f"{spec['index_variant']}_{dataset}_predictions{_output_key_suffix(suffix)}"] = str(pred_path)
    for suffix, speed_rows in speed_rows_by_suffix.items():
        name = f"{speed_prefix + '_' if speed_prefix else ''}minimap2_operational_speed{_policy_file_suffix(suffix)}.csv"
        speed_path = results_dir / name
        _write_csv(speed_path, speed_rows, ["index_variant", "dataset", "k", "w", "mapq_threshold", "num_reads", "num_bases", "mapping_seconds", "reads_per_second", "bases_per_second", "estimated_ms_per_read"])
        outputs[f"{speed_prefix + '_' if speed_prefix else ''}operational_speed{_output_key_suffix(suffix)}"] = str(speed_path)
    return outputs


def _minimap2_index_needs_rebuild(source_fasta: Path, index_path: Path) -> bool:
    if not index_path.exists():
        return True
    try:
        return source_fasta.stat().st_mtime > index_path.stat().st_mtime
    except FileNotFoundError:
        return True


def _evaluate_checkv_predictions(config: dict[str, Any], pred_dir: Path, results_dir: Path, plot: bool) -> dict[str, str]:
    outputs = {}
    for suffix, _min_rejection in _minimap2_threshold_policy_specs(config):
        rows = []
        pattern = f"*_predictions{_policy_file_suffix(suffix)}.tsv" if suffix else "*_predictions.tsv"
        for path in sorted(pred_dir.glob(pattern)):
            rows.extend(read_tsv(path))
        if not rows:
            raise RuntimeError(f"No CheckV FAST minimap2 prediction TSV files found under {pred_dir}.")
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
        _write_csv(summary_path, summary, ["index_variant", "prefix_length", "viral_recall", "false_viral_rejection_rate", "background_rejection", "viral_fraction_before", "viral_fraction_after", "enrichment_factor", "total_kept_fraction", "reads_per_second", "estimated_ms_per_read"])
        outputs[f"viral_recall_by_ani{_output_key_suffix(suffix)}"] = str(viral_path)
        outputs[f"background_rejection_by_group{_output_key_suffix(suffix)}"] = str(background_path)
        outputs[f"wastewater_enrichment{_output_key_suffix(suffix)}"] = str(enrichment_path)
        outputs[f"adaptive_sampling_poc_summary{_output_key_suffix(suffix)}"] = str(summary_path)
        if plot:
            outputs.update({key: str(value) for key, value in _plot_ani_benchmark(config, viral_recall, background, enrichment, speed, suffix=suffix).items()})
    return outputs


def _family_out_families(config: dict[str, Any]) -> list[str]:
    families = config.get("family_out", {}).get("families") or CHECKV_FAST_DEFAULT_FAMILIES
    return ["Coronaviridae" if str(family) == "Corovoridae" else str(family) for family in families]


def _family_out_train_rows(viruses: list[dict[str, Any]], selected: list[dict[str, Any]], family: str) -> list[dict[str, Any]]:
    held = {row["accession"] for row in selected if row.get("role") in {"test", "validation"}}
    return [row for row in viruses if row.get("family") != family and row["accession"] not in held]


def _family_out_test_rows(config: dict[str, Any], viruses: list[dict[str, Any]], family: str) -> list[dict[str, Any]]:
    rows = [dict(row, ani_to_nearest_index="", ani_index_bin="family_out") for row in viruses if row.get("family") == family]
    cap = config.get("family_out", {}).get("test_genomes_per_family")
    if cap and len(rows) > int(cap):
        rng = random.Random(f"{config['project'].get('seed', 42)}|family_out|{family}")
        rows = sorted(rng.sample(rows, int(cap)), key=lambda row: row["accession"])
    if not rows:
        print(f"[family-out] WARNING: no curated target viruses for {family}", flush=True)
    return rows


def _family_index_fasta(config: dict[str, Any], family: str) -> Path:
    return Path(config["paths"]["index_fasta_dir"]) / "family_out" / family / f"viral_train_minus_{family}.fa"


def _family_reads_dir(config: dict[str, Any], family: str) -> Path:
    return Path(config["paths"]["reads_dir"]) / "family_out" / family


def _write_family_positive_manifest(config: dict[str, Any], family: str, rows: list[dict[str, Any]]) -> None:
    path = Path(config["paths"]["root"]) / "ml" / "family_out" / family / "train_manifest.tsv"
    write_tsv(path, [_positive_manifest_row(row) for row in rows], _positive_manifest_fields())


def _write_family_experiment_manifest(config: dict[str, Any], family: str, train_rows: list[dict[str, Any]], selected: list[dict[str, Any]], truth: Path) -> None:
    val = {row["accession"] for row in selected if row.get("role") == "validation" and row.get("family") != family}
    negatives = read_tsv(_metadata_output_path(config, "split_assignments", "checkv_fast_split_assignments.tsv"))
    row = {
        "experiment_id": f"family_out_{family}",
        "positive_train_accessions": _join_accessions(row["accession"] for row in train_rows),
        "positive_validation_accessions": _join_accessions(val),
        "positive_test_accessions": _join_accessions(row["source_accession"] for row in _read_csv(truth)),
        "negative_train_accessions": _join_accessions(row["accession"] for row in negatives if row.get("ml_split") == "train"),
        "negative_validation_accessions": _join_accessions(row["accession"] for row in negatives if row.get("ml_split") == "val"),
        "negative_test_accessions": _join_accessions(row["accession"] for row in negatives if row.get("ml_split") == "test"),
        "minimap2_index_fasta": str(_family_index_fasta(config, family)),
        "cnn_train_manifest": str(Path(config["paths"]["root"]) / "ml" / "family_out" / family / "train_manifest.tsv"),
        "validation_truth": str(Path(config["paths"]["reads_dir"]) / "viral_validation_fast_truth.csv"),
        "test_truth": str(truth),
    }
    _append_or_replace_experiment_manifest(config, row)


def _family_out_recall_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out = []
    for key, group in _group(rows, ["index_variant", "family", "prefix_length"]).items():
        out.append({"method": key[0], "family": key[1], "prefix_length": key[2], "n": len(group), "viral_recall": f"{(sum(int(row['decision']) for row in group) / len(group)) if group else 0.0:.6f}"})
    return sorted(out, key=lambda row: (row["family"], int(row["prefix_length"]), row["method"]))


def _species_out_value(config: dict[str, Any]) -> str:
    species = str(config.get("species_out", {}).get("species", "")).strip()
    if not species:
        raise RuntimeError("species_out.species is required for species-out runs.")
    return species


def _safe_species(species: str) -> str:
    return "".join(char.lower() if char.isalnum() else "_" for char in species).strip("_")


def _species_out_experiment_id(config: dict[str, Any]) -> str:
    return f"{CHECKV_FAST_SPECIES_OUT_EXPERIMENT_PREFIX}{_safe_species(_species_out_value(config))}"


def _species_out_rows(
    config: dict[str, Any],
    viruses: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    species = _species_out_value(config)
    rows = [row for row in viruses if str(row.get("species", "")).strip() == species]
    by_accession = {row["accession"]: row for row in rows if row.get("accession")}
    validation_accessions = [normalize_accession(value) for value in config.get("species_out", {}).get("validation_accessions", [])]
    test_accessions = [normalize_accession(value) for value in config.get("species_out", {}).get("test_accessions", [])]
    if not test_accessions:
        raise RuntimeError("species_out.test_accessions is required for species-out runs.")
    missing = [acc for acc in validation_accessions + test_accessions if acc not in by_accession]
    if missing:
        raise RuntimeError(f"Species-out configured accessions are not curated {species} rows: {missing}")
    validation_rows = [by_accession[acc] for acc in validation_accessions]
    test_rows = [by_accession[acc] for acc in test_accessions]
    assigned = set(validation_accessions) | set(test_accessions)
    unassigned = sorted(set(by_accession) - assigned)
    if unassigned:
        raise RuntimeError(f"Unassigned {species} species-out accessions: {unassigned}. Add them to validation_accessions or test_accessions.")
    return rows, validation_rows, test_rows


def _species_truth_row(row: dict[str, Any], ani_bin: str) -> dict[str, Any]:
    return {**row, "ani_to_nearest_index": "", "ani_index_bin": ani_bin}


def _species_positive_manifest_path(config: dict[str, Any]) -> Path:
    return Path(config["paths"]["root"]) / "ml" / "species_out" / _safe_species(_species_out_value(config)) / "train_manifest.tsv"


def _write_species_positive_manifest(config: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    write_tsv(_species_positive_manifest_path(config), [_positive_manifest_row(row) for row in rows], _positive_manifest_fields())


def _copy_species_out_negative_reads(config: dict[str, Any], force: bool = False) -> dict[str, str]:
    source_dir_value = config.get("species_out", {}).get("source_reads_dir")
    if not source_dir_value:
        return {}
    source_dir = Path(source_dir_value)
    target_dir = ensure_dir(config["paths"]["reads_dir"])
    outputs: dict[str, str] = {}
    for dataset in ["negative_validation_fast", "negative_test_fast"]:
        for suffix in ["truth.csv", "prefixes.fasta"]:
            src = source_dir / f"{dataset}_{suffix}"
            dst = target_dir / f"{dataset}_{suffix}"
            if not src.exists():
                continue
            if force or not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime:
                shutil.copyfile(src, dst)
            outputs[f"{dataset}_{suffix.replace('.', '_')}"] = str(dst)
    return outputs


def _write_species_experiment_manifest(
    config: dict[str, Any],
    train_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    validation_truth: Path,
    test_truth: Path,
) -> None:
    negatives = read_tsv(_metadata_output_path(config, "split_assignments", "checkv_fast_split_assignments.tsv"))
    row = {
        "experiment_id": _species_out_experiment_id(config),
        "positive_train_accessions": _join_accessions(row["accession"] for row in train_rows),
        "positive_validation_accessions": _join_accessions(row["accession"] for row in validation_rows),
        "positive_test_accessions": _join_accessions(row["accession"] for row in test_rows),
        "negative_train_accessions": _join_accessions(row["accession"] for row in negatives if row.get("ml_split") == "train"),
        "negative_validation_accessions": _join_accessions(row["accession"] for row in negatives if row.get("ml_split") == "val"),
        "negative_test_accessions": _join_accessions(row["accession"] for row in negatives if row.get("ml_split") == "test"),
        "minimap2_index_fasta": str(Path(config["paths"]["index_fasta_dir"]) / "viral_human_train_matched.fa"),
        "cnn_train_manifest": str(_species_positive_manifest_path(config)),
        "validation_truth": str(validation_truth),
        "test_truth": str(test_truth),
    }
    _append_or_replace_experiment_manifest(config, row)


def _speciesout_minimap2_comparison_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    pred_dir = Path(config["paths"]["results_dir"]) / "predictions"
    for path in sorted(pred_dir.glob("*_viral_test_fast_predictions.tsv")):
        rows.extend(_speciesout_metric_rows(read_tsv(path), dataset="species_out_test", method_prefix="minimap2"))
    for path in sorted(pred_dir.glob("*_negative_test_fast_predictions.tsv")):
        rows.extend(_speciesout_metric_rows(read_tsv(path), dataset="negative_test_fast", method_prefix="minimap2"))
    return rows


def _speciesout_cnn_comparison_rows(ml_config: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    model = ml_config["model"]["name"]
    pred_dir = Path(ml_config["outputs"]["root"]) / "predictions"
    for dataset in ["species_out_test", "negative_test_fast"]:
        path = pred_dir / f"{dataset}_{model}_predictions.tsv"
        if path.exists():
            rows.extend(_speciesout_metric_rows(read_tsv(path), dataset=dataset, method_prefix=model))
    return rows


def _speciesout_metric_rows(predictions: list[dict[str, str]], dataset: str, method_prefix: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key, group in _group(predictions, ["index_variant", "prefix_length"]).items():
        prefix = key[1]
        method = method_prefix if method_prefix != "minimap2" else key[0]
        positives = [row for row in group if row.get("source_class") == "target_viral"]
        negatives = [row for row in group if row.get("source_class") != "target_viral"]
        if positives:
            recall = sum(int(row["decision"]) for row in positives) / len(positives)
            out.append({"method": method, "dataset": dataset, "metric": "viral_recall", "prefix_length": prefix, "n": len(positives), "value": f"{recall:.6f}"})
        if negatives:
            rejection = sum(1 - int(row["decision"]) for row in negatives) / len(negatives)
            out.append({"method": method, "dataset": dataset, "metric": "background_rejection", "prefix_length": prefix, "n": len(negatives), "value": f"{rejection:.6f}"})
    return sorted(out, key=lambda row: (row["dataset"], row["metric"], int(row["prefix_length"]), row["method"]))


def _plot_speciesout_comparison(config: dict[str, Any], rows: list[dict[str, Any]]) -> Path:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for plotting.") from exc
    results_dir = Path(config.get("comparison", {}).get("results_dir", config["paths"]["results_dir"]))
    fig_dir = ensure_dir(results_dir / "figures")
    output = fig_dir / "fig_species_out_minimap2_vs_cnn.png"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    panels = [("viral_recall", "species_out_test", "SARS-CoV-2 recall"), ("background_rejection", "negative_test_fast", "background rejection")]
    for ax, (metric, dataset, title) in zip(axes, panels):
        part = [row for row in rows if row["metric"] == metric and row["dataset"] == dataset]
        prefixes = sorted({int(row["prefix_length"]) for row in part})
        for method in sorted({row["method"] for row in part}):
            by_prefix = {int(row["prefix_length"]): row for row in part if row["method"] == method}
            ax.plot(prefixes, [float(by_prefix[p]["value"]) if p in by_prefix else float("nan") for p in prefixes], marker="o", label=method)
        ax.set_title(title)
        ax.set_xlabel("prefix length")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("fraction")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def _plot_family_out_recall(config: dict[str, Any], rows: list[dict[str, Any]], filename: str) -> Path:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for plotting.") from exc
    fig_dir = ensure_dir(Path(config["paths"]["results_dir"]) / "figures")
    output = fig_dir / filename
    families = sorted({row["family"] for row in rows})
    prefixes = sorted({int(row["prefix_length"]) for row in rows})
    fig, axes = plt.subplots(1, max(1, len(families)), figsize=(4.0 * max(1, len(families)), 4), sharey=True, squeeze=False)
    for ax, family in zip(axes[0], families):
        part = [row for row in rows if row["family"] == family]
        for method in sorted({row["method"] for row in part}):
            by_prefix = {int(row["prefix_length"]): row for row in part if row["method"] == method}
            ax.plot(prefixes, [float(by_prefix[p]["viral_recall"]) if p in by_prefix else float("nan") for p in prefixes], marker="o", label=method)
        ax.set_title(family)
        ax.set_xlabel("prefix length")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, alpha=0.25)
    if families:
        axes[0][0].set_ylabel("viral recall")
        axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def _expected_positive_train_accessions(config: dict[str, Any], viruses: list[dict[str, str]], selected: list[dict[str, str]], experiment: str) -> set[str]:
    held = {row["accession"] for row in selected if row.get("role") in {"test", "validation"}}
    if experiment.startswith("family_out_"):
        family = experiment.replace("family_out_", "", 1)
        return {row["accession"] for row in viruses if row["accession"] not in held and row.get("family") != family}
    if experiment.startswith(CHECKV_FAST_SPECIES_OUT_EXPERIMENT_PREFIX):
        species = _species_out_value(config)
        return {row["accession"] for row in viruses if row.get("species") != species}
    return {row["accession"] for row in viruses if row["accession"] not in held}


def _minimap2_index_fasta_for_experiment(config: dict[str, Any], experiment: str) -> Path:
    if experiment.startswith("family_out_"):
        return _family_index_fasta(config, experiment.replace("family_out_", "", 1))
    return Path(config["paths"]["index_fasta_dir"]) / "viral_human_train_matched.fa"


def _cnn_train_manifest_for_experiment(config: dict[str, Any], experiment: str) -> Path:
    if experiment.startswith("family_out_"):
        return Path(config["paths"]["root"]) / "ml" / "family_out" / experiment.replace("family_out_", "", 1) / "train_manifest.tsv"
    if experiment.startswith(CHECKV_FAST_SPECIES_OUT_EXPERIMENT_PREFIX):
        return _species_positive_manifest_path(config)
    return Path(config["paths"]["root"]) / "ml" / "ani_checkv_fast" / "train_manifest.tsv"


def _truth_paths_for_experiment(config: dict[str, Any], experiment: str) -> tuple[Path, Path]:
    if experiment.startswith("family_out_"):
        family = experiment.replace("family_out_", "", 1)
        return Path(config["paths"]["reads_dir"]) / "viral_validation_fast_truth.csv", _family_reads_dir(config, family) / f"{CHECKV_FAST_FAMILY_DATASET}_truth.csv"
    return Path(config["paths"]["reads_dir"]) / "viral_validation_fast_truth.csv", Path(config["paths"]["reads_dir"]) / "viral_test_fast_truth.csv"


def _fasta_accessions(path: Path) -> set[str]:
    return {normalize_accession(record.record_id) for record in iter_fasta(path)}


def _positive_manifest_accessions(path: Path) -> set[str]:
    rows = read_tsv(path)
    return {row["accession"] for row in rows if row.get("label", "1") in {"1", 1} and row.get("accession")}


def _positive_manifest_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "accession": row.get("accession", ""),
        "source_class": "target_viral",
        "label": 1,
        "ml_split": "train",
        "species": row.get("species", "unknown"),
        "genus": row.get("genus", "unknown"),
        "family": row.get("family", "unknown"),
        "fasta_path": row.get("fasta_path", ""),
        "sequence_id": row.get("sequence_id", ""),
    }


def _positive_manifest_fields() -> list[str]:
    return ["accession", "source_class", "label", "ml_split", "species", "genus", "family", "fasta_path", "sequence_id"]


def _join_accessions(values: Iterable[str]) -> str:
    return ";".join(sorted({str(value) for value in values if value}))


def _fast_split_fields() -> list[str]:
    return [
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


def _safe_family(family: str) -> str:
    return "".join(char if char.isalnum() else "_" for char in family).strip("_")


def _preset_label(preset: str) -> str:
    out = []
    for char in str(preset).lower():
        out.append(char if char.isalnum() else "_")
    label = "".join(out).strip("_")
    while "__" in label:
        label = label.replace("__", "_")
    return label or "preset"
