from __future__ import annotations

import csv
import hashlib
import random
import subprocess
import tempfile
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from .characterization import (
    download_virus_host_db,
    load_human_host_accessions,
    require_tools,
    tool_env,
)
from .fasta import (
    FastaIndexRecord,
    FastaRecord,
    fetch_fasta_subsequence,
    iter_fasta,
    load_or_build_fasta_index,
    normalize_accession,
    write_fasta,
)
from .minimap2 import build_index, parse_paf_best, run_mapping
from .utils import ensure_dir, load_config, read_tsv, write_tsv


ANI_BENCHMARK_PREDICTION_COLUMNS = [
    "method",
    "index_variant",
    "k",
    "w",
    "mapq_threshold",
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
    "mapped",
    "mapq",
    "decision",
]

TRUTH_COLUMNS = [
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
    "sequence",
]

COMPARISON_BACKGROUND_REJECTIONS = (0.95, 0.90)


def load_ani_benchmark_config(path: str | Path) -> dict[str, Any]:
    config = load_config(path)
    config["_config_path"] = str(path)
    return config


def prepare_human_virus_ani_benchmark(config: dict[str, Any], download_host_db: bool = False) -> dict[str, Path]:
    _log("Starting human-virus ANI benchmark preparation")
    if download_host_db:
        _log("Downloading/checking Virus-Host DB")
        download_virus_host_db(_as_characterization_config(config))
    require_tools(config, ["skani"])
    metadata_dir = ensure_dir(config["paths"]["metadata_dir"])
    index_fasta_dir = ensure_dir(config["paths"]["index_fasta_dir"])

    _log("Loading complete human-infecting RefSeq viral genomes")
    viruses = _load_human_infecting_viruses(config)
    _log(f"Selected {len(viruses)} complete human-infecting viral genomes")
    human_path = metadata_dir / "human_infecting_viruses.csv"
    _write_csv(human_path, viruses, _virus_fields())
    _log(f"Wrote human-virus pool: {human_path}")

    _log("Computing nearest-neighbor ANI among human-infecting viruses with skani")
    neighbors = _compute_human_virus_neighbors(config, viruses)
    neighbors_path = metadata_dir / "human_virus_ani_neighbors.csv"
    _write_csv(neighbors_path, neighbors, ["accession", "nearest_accession", "ani", "ani_bin", "ani_status"])
    _log(f"Wrote ANI neighbor table: {neighbors_path}")

    _log("Selecting test and validation genomes from configured ANI bins")
    selected = _select_test_and_validation_genomes(config, viruses, neighbors)
    selected_path = metadata_dir / "human_virus_ani_selected_genomes.csv"
    _write_csv(selected_path, selected, _selected_fields())
    summary_path = metadata_dir / "human_virus_ani_bin_summary.csv"
    _write_csv(summary_path, _selection_summary(config, selected), ["ani_bin", "role", "selected", "target", "deficit"])
    _log(f"Wrote selected genomes: {selected_path}")
    _log(f"Wrote ANI bin summary: {summary_path}")

    _log("Writing all-human and removed-virus index FASTAs")
    _write_index_fastas(config, viruses, selected)
    _log("Computing selected-genome ANI to each index definition")
    ani_to_index = _compute_selected_ani_to_indexes(config, viruses, selected)
    ani_to_index_path = metadata_dir / "human_virus_ani_to_index.csv"
    _write_csv(ani_to_index_path, ani_to_index, ["accession", "role", "index_variant", "nearest_accession", "ani", "ani_bin", "ani_status"])
    _annotate_selected_with_index_ani(selected_path, ani_to_index_path)
    _log(f"Wrote selected-genome ANI-to-index table: {ani_to_index_path}")

    return {
        "human_infecting_viruses": human_path,
        "ani_neighbors": neighbors_path,
        "selected_genomes": selected_path,
        "bin_summary": summary_path,
        "ani_to_index": ani_to_index_path,
        "viral_human_all_fasta": index_fasta_dir / "viral_human_all.fa",
        "viral_human_minus_test_fasta": index_fasta_dir / "viral_human_minus_test.fa",
        "viral_human_minus_test_val_fasta": index_fasta_dir / "viral_human_minus_test_val.fa",
    }


def generate_ani_benchmark_reads(config: dict[str, Any]) -> dict[str, Path]:
    _log("Starting badread read generation for ANI benchmark")
    require_tools(config, ["badread"])
    reads_dir = ensure_dir(config["paths"]["reads_dir"])
    selected = _read_csv(Path(config["paths"]["metadata_dir"]) / "human_virus_ani_selected_genomes.csv")
    if not selected:
        raise RuntimeError("No selected viral genomes found. Run script 28 first.")
    outputs: dict[str, Path] = {}
    for role in ["test", "validation"]:
        rows = [row for row in selected if row.get("role") == role]
        dataset = f"viral_{role}"
        _log(f"Generating {dataset} reads from {len(rows)} viral genomes")
        truth_path, fasta_path = _generate_truth_and_prefixes(config, rows, dataset, reads_dir, viral=True)
        outputs[f"{dataset}_truth"] = truth_path
        outputs[f"{dataset}_fasta"] = fasta_path

    _log("Selecting negative-control genomes from existing characterization pools")
    negative_rows_by_group = _negative_control_rows(config)
    all_negative_truth: list[dict[str, Any]] = []
    for group, rows in sorted(negative_rows_by_group.items()):
        _log(f"Generating negative_{group} reads from {len(rows)} genomes/accessions")
        truth_path, fasta_path = _generate_truth_and_prefixes(config, rows, f"negative_{group}", reads_dir, viral=False)
        outputs[f"negative_{group}_truth"] = truth_path
        outputs[f"negative_{group}_fasta"] = fasta_path
        all_negative_truth.extend(_read_csv(truth_path))
    negative_all_truth = reads_dir / "negative_all_truth.csv"
    negative_all_fasta = reads_dir / "negative_all_prefixes.fasta"
    _write_csv(negative_all_truth, all_negative_truth, TRUTH_COLUMNS)
    _write_truth_fasta(negative_all_fasta, all_negative_truth)
    _log(f"Wrote combined negative controls: {negative_all_truth} ({len(all_negative_truth)} prefixes)")
    outputs["negative_all_truth"] = negative_all_truth
    outputs["negative_all_fasta"] = negative_all_fasta

    _log("Writing wastewater mixture from viral test and negative-control read pools")
    mix_truth, mix_fasta = _write_wastewater_mixture(config)
    outputs["wastewater_mixture_truth"] = mix_truth
    outputs["wastewater_mixture_fasta"] = mix_fasta
    return outputs


def tune_minimap2_ani_benchmark(config: dict[str, Any]) -> dict[str, Path]:
    _log("Starting minimap2 k/w/mapq tuning on validation reads only")
    require_tools(config, ["minimap2"])
    results_dir = ensure_dir(Path(config["paths"]["results_dir"]))
    tuning_dir = ensure_dir(results_dir / "tuning")
    query_truth = _load_tuning_truth(config)
    query_fasta = tuning_dir / "validation_tuning_queries.fasta"
    _write_truth_fasta(query_fasta, query_truth)
    _log(f"Tuning query set: {len(query_truth)} prefixes -> {query_fasta}")

    rows: list[dict[str, Any]] = []
    total_variants = 2 * len(config["minimap2"]["k_values"]) * len(config["minimap2"]["w_values"])
    variant_idx = 0
    for index_variant, fasta_name in {
        "all_human": "viral_human_all.fa",
        "minus_test": "viral_human_minus_test_val.fa",
    }.items():
        source_fasta = Path(config["paths"]["index_fasta_dir"]) / fasta_name
        for k in config["minimap2"]["k_values"]:
            for w in config["minimap2"]["w_values"]:
                variant_idx += 1
                _log(f"[tuning {variant_idx}/{total_variants}] index={index_variant} k={k} w={w}")
                index_path = Path(config["paths"]["index_dir"]) / "tuning" / f"{index_variant}_k{k}_w{w}.mmi"
                if not index_path.exists():
                    _log(f"Building tuning index: {index_path}")
                    build_index(config["tools"].get("minimap2", "minimap2"), source_fasta, index_path, preset=config["minimap2"]["preset"], k=int(k), w=int(w))
                else:
                    _log(f"Using existing tuning index: {index_path}")
                paf_path = tuning_dir / f"{index_variant}_k{k}_w{w}.paf"
                seconds = run_mapping(config["tools"].get("minimap2", "minimap2"), config["minimap2"]["preset"], int(config["minimap2"]["threads"]), index_path, query_fasta, paf_path)
                _log(f"Mapped tuning reads in {seconds:.2f}s -> {paf_path}")
                best = parse_paf_best(paf_path)
                for mapq in config["minimap2"]["mapq_thresholds"]:
                    metrics = _binary_metrics(query_truth, best, int(mapq))
                    rows.append({"index_variant": index_variant, "k": k, "w": w, "mapq_threshold": mapq, **metrics})

    tuning_path = results_dir / "minimap2_tuning_results.csv"
    _write_csv(tuning_path, rows, ["index_variant", "k", "w", "mapq_threshold", "viral_recall", "background_rejection", "score", "n_viral", "n_background"])
    outputs: dict[str, Path] = {"tuning_results": tuning_path}
    for suffix, min_rejection in _minimap2_threshold_policy_specs(config):
        policy_config = _config_with_minimap2_background_rejection(config, min_rejection)
        selected_rows = [_select_minimap2_params(policy_config, rows, variant) for variant in ["all_human", "minus_test"]]
        selected_path = _selected_params_path(results_dir, suffix)
        _write_csv(selected_path, selected_rows, ["index_variant", "k", "w", "mapq_threshold", "viral_recall", "background_rejection", "score", "selection_rule"])
        outputs[f"selected_params{_output_key_suffix(suffix)}"] = selected_path
        for row in selected_rows:
            _log(
                "Selected minimap2 params "
                f"{row['index_variant']} {suffix or 'default'}: "
                f"k={row['k']} w={row['w']} mapq={row['mapq_threshold']} "
                f"viral_recall={row['viral_recall']} background_rejection={row['background_rejection']}"
            )
    return outputs


def _minimap2_threshold_policy_specs(config: dict[str, Any]) -> list[tuple[str, float]]:
    default = float(config.get("minimap2", {}).get("min_background_rejection", 0.99))
    specs = [("", default)]
    configured = config.get("minimap2", {}).get("comparison_background_rejections", COMPARISON_BACKGROUND_REJECTIONS)
    for value in configured:
        min_rejection = float(value)
        if abs(min_rejection - default) < 1e-9:
            continue
        suffix = _background_rejection_suffix(min_rejection)
        if suffix not in {item[0] for item in specs}:
            specs.append((suffix, min_rejection))
    return specs


def _config_with_minimap2_background_rejection(config: dict[str, Any], min_rejection: float) -> dict[str, Any]:
    policy_config = {**config, "minimap2": dict(config.get("minimap2", {}))}
    policy_config["minimap2"]["min_background_rejection"] = float(min_rejection)
    return policy_config


def _background_rejection_suffix(min_rejection: float) -> str:
    return f"br{int(round(float(min_rejection) * 100))}"


def _policy_file_suffix(suffix: str) -> str:
    return f"_{suffix}" if suffix else ""


def _output_key_suffix(suffix: str) -> str:
    return f"_{suffix}" if suffix else ""


def _selected_params_path(results_dir: Path, suffix: str) -> Path:
    return results_dir / f"minimap2_selected_params{_policy_file_suffix(suffix)}.csv"


def _load_selected_params_by_policy(config: dict[str, Any], results_dir: Path) -> dict[str, dict[str, dict[str, str]]]:
    out: dict[str, dict[str, dict[str, str]]] = {}
    for suffix, _min_rejection in _minimap2_threshold_policy_specs(config):
        path = _selected_params_path(results_dir, suffix)
        if not path.exists():
            raise RuntimeError(f"Missing selected minimap2 parameters for {suffix or 'default'}: {path}. Run script 30 first.")
        selected = {row["index_variant"]: row for row in _read_csv(path)}
        if not selected:
            raise RuntimeError(f"No selected minimap2 parameters found in {path}. Run script 30 first.")
        out[suffix] = selected
    return out


def _final_paf_path(paf_dir: Path, index_variant: str, dataset: str, suffix: str, k: int, w: int) -> Path:
    if not suffix:
        return paf_dir / f"{index_variant}_{dataset}.paf"
    return paf_dir / f"{index_variant}_{dataset}_{suffix}_k{k}_w{w}.paf"


def run_minimap2_ani_benchmark(config: dict[str, Any]) -> dict[str, Path]:
    _log("Starting final minimap2 ANI benchmark mapping")
    require_tools(config, ["minimap2"])
    results_dir = ensure_dir(Path(config["paths"]["results_dir"]))
    pred_dir = ensure_dir(results_dir / "predictions")
    paf_dir = ensure_dir(results_dir / "paf")
    selected_by_policy = _load_selected_params_by_policy(config, results_dir)

    outputs: dict[str, Path] = {}
    speed_rows_by_suffix: dict[str, list[dict[str, Any]]] = {suffix: [] for suffix, _ in _minimap2_threshold_policy_specs(config)}
    mapped_cache: dict[tuple[str, str, int, int], tuple[dict[str, dict[str, Any]], float]] = {}
    datasets = {
        "viral_test": (
            Path(config["paths"]["reads_dir"]) / "viral_test_truth.csv",
            Path(config["paths"]["reads_dir"]) / "viral_test_prefixes.fasta",
        ),
        "negative_all": (
            Path(config["paths"]["reads_dir"]) / "negative_all_truth.csv",
            Path(config["paths"]["reads_dir"]) / "negative_all_prefixes.fasta",
        ),
        "wastewater_mixture": (
            Path(config["paths"]["reads_dir"]) / "wastewater_mixture_truth.csv",
            Path(config["paths"]["reads_dir"]) / "wastewater_mixture_prefixes.fasta",
        ),
    }
    final_fastas = {
        "all_human": "viral_human_all.fa",
        "minus_test": "viral_human_minus_test.fa",
    }
    for suffix, selected in selected_by_policy.items():
        for index_variant, fasta_name in final_fastas.items():
            params = selected[index_variant]
            k, w, mapq = int(params["k"]), int(params["w"]), int(params["mapq_threshold"])
            index_path = Path(config["paths"]["index_dir"]) / f"{index_variant}_k{k}_w{w}.mmi"
            source_fasta = Path(config["paths"]["index_fasta_dir"]) / fasta_name
            _log(f"Final index variant {index_variant} {suffix or 'default'}: k={k} w={w} mapq={mapq}")
            if not index_path.exists():
                _log(f"Building final index: {index_path}")
                build_index(config["tools"].get("minimap2", "minimap2"), source_fasta, index_path, preset=config["minimap2"]["preset"], k=k, w=w)
            for dataset, (truth_path, fasta_path) in datasets.items():
                if not truth_path.exists() or not fasta_path.exists():
                    _log(f"Skipping missing dataset {dataset}")
                    continue
                truth_rows = _read_csv(truth_path)
                truth_count = len(truth_rows)
                total_bases = sum(len(row.get("sequence", "")) for row in truth_rows)
                cache_key = (index_variant, dataset, k, w)
                if cache_key in mapped_cache:
                    best, seconds = mapped_cache[cache_key]
                    _log(f"Using cached final mapping {index_variant}/{dataset} k={k} w={w}")
                else:
                    _log(f"Mapping {index_variant}/{dataset}: {truth_count} prefixes")
                    paf_path = _final_paf_path(paf_dir, index_variant, dataset, suffix, k, w)
                    seconds = run_mapping(config["tools"].get("minimap2", "minimap2"), config["minimap2"]["preset"], int(config["minimap2"]["threads"]), index_path, fasta_path, paf_path)
                    best = parse_paf_best(paf_path)
                    mapped_cache[cache_key] = (best, seconds)
                speed_rows_by_suffix[suffix].append(_mapping_speed_row(index_variant, dataset, k, w, mapq, truth_count, total_bases, seconds))
                prediction_rows = _prediction_rows(truth_rows, best, index_variant, k, w, mapq)
                pred_path = pred_dir / f"{index_variant}_{dataset}_predictions{_policy_file_suffix(suffix)}.tsv"
                write_tsv(pred_path, prediction_rows, ANI_BENCHMARK_PREDICTION_COLUMNS)
                outputs[f"{index_variant}_{dataset}_predictions{_output_key_suffix(suffix)}"] = pred_path
                _log(f"Wrote {index_variant}/{dataset} predictions {suffix or 'default'} -> {pred_path}")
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
        outputs[f"operational_speed{_output_key_suffix(suffix)}"] = speed_path
        _log(f"Wrote operational speed table {suffix or 'default'}: {speed_path}")
    return outputs


def evaluate_minimap2_ani_benchmark(config: dict[str, Any], plot: bool = False) -> dict[str, Path]:
    _log("Starting ANI benchmark evaluation")
    results_dir = ensure_dir(Path(config["paths"]["results_dir"]))
    pred_dir = results_dir / "predictions"
    outputs = {
        **_evaluate_minimap2_policy(config, pred_dir, results_dir, suffix="", plot=plot),
    }
    for suffix, _min_rejection in _minimap2_threshold_policy_specs(config):
        if not suffix:
            continue
        outputs.update(_evaluate_minimap2_policy(config, pred_dir, results_dir, suffix=suffix, plot=plot))
    return outputs


def _evaluate_minimap2_policy(config: dict[str, Any], pred_dir: Path, results_dir: Path, suffix: str, plot: bool) -> dict[str, Path]:
    rows: list[dict[str, str]] = []
    for path in _prediction_paths_for_policy(pred_dir, suffix):
        file_rows = read_tsv(path)
        _log(f"Loaded predictions {suffix or 'default'}: {path} ({len(file_rows)} rows)")
        rows.extend(file_rows)
    if not rows:
        raise RuntimeError(f"No minimap2 prediction TSV files found for {suffix or 'default'} under {pred_dir}. Run script 31 first.")
    viral_recall = _viral_recall_by_ani(rows)
    background = _background_rejection_by_group(rows)
    enrichment = _wastewater_enrichment(rows)
    speed = _read_optional_csv(results_dir / f"minimap2_operational_speed{_policy_file_suffix(suffix)}.csv")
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
    _log(f"Wrote viral recall metrics {suffix or 'default'}: {viral_path}")
    _log(f"Wrote background rejection metrics {suffix or 'default'}: {background_path}")
    _log(f"Wrote wastewater enrichment metrics {suffix or 'default'}: {enrichment_path}")
    _log(f"Wrote adaptive sampling PoC summary {suffix or 'default'}: {summary_path}")
    key_suffix = _output_key_suffix(suffix)
    outputs = {
        f"viral_recall_by_ani{key_suffix}": viral_path,
        f"background_rejection_by_group{key_suffix}": background_path,
        f"wastewater_enrichment{key_suffix}": enrichment_path,
        f"adaptive_sampling_poc_summary{key_suffix}": summary_path,
    }
    if plot:
        outputs.update(_plot_ani_benchmark(config, viral_recall, background, enrichment, speed, suffix=suffix))
    return outputs


def _prediction_paths_for_policy(pred_dir: Path, suffix: str) -> list[Path]:
    if suffix:
        return sorted(pred_dir.glob(f"*_predictions{_policy_file_suffix(suffix)}.tsv"))
    return sorted(pred_dir.glob("*_predictions.tsv"))


def ani_selection_bin(value: float | str, bins: list[list[float]]) -> str:
    ani = float(value)
    for left, right in bins:
        if ani >= float(left) and ani < float(right):
            return _bin_label(left, right)
    return "out_of_range"


def _load_human_infecting_viruses(config: dict[str, Any]) -> list[dict[str, Any]]:
    fasta_path = Path(config["inputs"]["refseq_viral_fasta"])
    metadata_path = Path(config["inputs"]["refseq_viral_metadata"])
    host_accessions = load_human_host_accessions(_as_characterization_config(config))
    if host_accessions:
        _log(f"Virus-Host DB human accession filter contains {len(host_accessions)} accessions")
    else:
        _log("Virus-Host DB human accession filter is empty; falling back to RefSeq metadata Host column")
    _log(f"Indexing RefSeq Viral FASTA records from {fasta_path}")
    fasta_records = {normalize_accession(record.record_id): record for record in iter_fasta(fasta_path)}
    if not fasta_records:
        raise RuntimeError(f"No FASTA records found in {fasta_path}")
    rows: list[dict[str, Any]] = []
    with open(metadata_path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            accession = normalize_accession(row.get("Accession", ""))
            if not accession:
                continue
            host_text = row.get("Host", "")
            human_by_metadata = "homo sapiens" in host_text.lower() or "human" in host_text.lower()
            if host_accessions:
                if accession not in host_accessions:
                    continue
            elif not human_by_metadata:
                continue
            record = fasta_records.get(accession)
            if record is None:
                continue
            if str(row.get("Nuc_Completeness", "")).lower() != "complete":
                continue
            rows.append(
                {
                    "accession": accession,
                    "sequence_id": record.record_id,
                    "species": row.get("Species", "") or row.get("Organism_Name", "") or "unknown",
                    "genus": row.get("Genus", "") or "unknown",
                    "family": row.get("Family", "") or "unknown",
                    "host": host_text,
                    "molecule_type": row.get("Molecule_type", ""),
                    "length": len(record.sequence),
                    "fasta_path": str(fasta_path),
                }
            )
    rows = sorted({row["accession"]: row for row in rows}.values(), key=lambda row: row["accession"])
    if not rows:
        raise RuntimeError("No complete human-infecting RefSeq viral genomes were selected.")
    return rows


def _compute_human_virus_neighbors(config: dict[str, Any], viruses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    hits = _run_skani_search(config, viruses, viruses, "human_virus_all_vs_all", top_n=int(config["ani"].get("search_top_n", 20)), allow_self=False)
    by_query = {row["query_accession"]: row for row in hits}
    out = []
    bins = [[float(x[0]), float(x[1])] for x in config["ani"]["selection_bins"]]
    sentinel = float(config["ani"].get("sentinel_below_floor", 60))
    for virus in viruses:
        hit = by_query.get(virus["accession"])
        ani = float(hit["ani"]) if hit else sentinel
        out.append(
            {
                "accession": virus["accession"],
                "nearest_accession": hit.get("reference_accession", "") if hit else "",
                "ani": f"{ani:.4f}",
                "ani_bin": ani_selection_bin(ani, bins),
                "ani_status": "ok" if hit else "below_skani_floor",
            }
        )
    return out


def _select_test_and_validation_genomes(config: dict[str, Any], viruses: list[dict[str, Any]], neighbors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    virus_by_acc = {row["accession"]: row for row in viruses}
    by_bin: dict[str, list[dict[str, Any]]] = defaultdict(list)
    wanted_bins = [_bin_label(left, right) for left, right in config["ani"]["selection_bins"]]
    for row in neighbors:
        if row["ani_bin"] in wanted_bins:
            by_bin[row["ani_bin"]].append({**virus_by_acc[row["accession"]], **row})
    seed = int(config["project"]["seed"])
    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    for bin_label in wanted_bins:
        candidates = by_bin.get(bin_label, [])
        _log(f"ANI bin {bin_label}: {len(candidates)} candidates before test/validation selection")
        test_rows = _diverse_sample(candidates, int(config["ani"]["test_genomes_per_bin"]), seed, f"{bin_label}|test", used)
        used.update(row["accession"] for row in test_rows)
        val_candidates = [row for row in candidates if row["accession"] not in used]
        val_rows = _diverse_sample(val_candidates, int(config["ani"]["validation_genomes_per_bin"]), seed, f"{bin_label}|validation", used)
        used.update(row["accession"] for row in val_rows)
        for role, rows in [("test", test_rows), ("validation", val_rows)]:
            for row in rows:
                selected.append(
                    {
                        **{key: row.get(key, "") for key in _virus_fields()},
                        "role": role,
                        "selection_ani": row.get("ani", ""),
                        "selection_ani_bin": bin_label,
                        "nearest_neighbor_accession": row.get("nearest_accession", ""),
                    }
                )
    return selected


def _diverse_sample(candidates: list[dict[str, Any]], limit: int, seed: int, salt: str, used: set[str]) -> list[dict[str, Any]]:
    candidates = [row for row in candidates if row["accession"] not in used]
    if len(candidates) <= limit:
        return sorted(candidates, key=lambda row: row["accession"])
    rng_seed = int.from_bytes(hashlib.blake2b(f"{seed}|{salt}".encode("utf-8"), digest_size=8).digest(), "big")
    rng = random.Random(rng_seed)
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    selected: list[dict[str, Any]] = []
    seen_families: set[str] = set()
    seen_genera: set[str] = set()
    seen_species: set[str] = set()
    for row in shuffled:
        if len(selected) >= limit:
            break
        family, genus, species = row.get("family", ""), row.get("genus", ""), row.get("species", "")
        if family in seen_families and genus in seen_genera and species in seen_species:
            continue
        selected.append(row)
        seen_families.add(family)
        seen_genera.add(genus)
        seen_species.add(species)
    for row in shuffled:
        if len(selected) >= limit:
            break
        if row not in selected:
            selected.append(row)
    return sorted(selected, key=lambda row: row["accession"])


def _selection_summary(config: dict[str, Any], selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    targets = {"test": int(config["ani"]["test_genomes_per_bin"]), "validation": int(config["ani"]["validation_genomes_per_bin"])}
    for bin_pair in config["ani"]["selection_bins"]:
        bin_label = _bin_label(bin_pair[0], bin_pair[1])
        for role, target in targets.items():
            n = sum(1 for row in selected if row["selection_ani_bin"] == bin_label and row["role"] == role)
            out.append({"ani_bin": bin_label, "role": role, "selected": n, "target": target, "deficit": max(0, target - n)})
    return out


def _write_index_fastas(config: dict[str, Any], viruses: list[dict[str, Any]], selected: list[dict[str, Any]]) -> None:
    index_dir = ensure_dir(config["paths"]["index_fasta_dir"])
    test = {row["accession"] for row in selected if row["role"] == "test"}
    val = {row["accession"] for row in selected if row["role"] == "validation"}
    all_path = index_dir / "viral_human_all.fa"
    minus_test_path = index_dir / "viral_human_minus_test.fa"
    minus_test_val_path = index_dir / "viral_human_minus_test_val.fa"
    _write_virus_fasta(all_path, viruses)
    _write_virus_fasta(minus_test_path, [row for row in viruses if row["accession"] not in test])
    _write_virus_fasta(minus_test_val_path, [row for row in viruses if row["accession"] not in test and row["accession"] not in val])
    _log(f"Index FASTA all_human: {all_path} ({len(viruses)} genomes)")
    _log(f"Index FASTA minus_test: {minus_test_path} ({len(viruses) - len(test)} genomes; removed test={len(test)})")
    _log(f"Index FASTA minus_test_val: {minus_test_val_path} ({len(viruses) - len(test) - len(val)} genomes; removed validation={len(val)})")


def _write_virus_fasta(path: Path, rows: list[dict[str, Any]]) -> None:
    by_accession = {row["accession"]: row for row in rows}
    fasta_path = Path(next(iter(by_accession.values()))["fasta_path"]) if by_accession else None
    wanted = set(by_accession)

    def records() -> Iterable[tuple[str, str]]:
        if not fasta_path:
            return
        for record in iter_fasta(fasta_path):
            accession = normalize_accession(record.record_id)
            if accession in wanted:
                yield accession, record.sequence

    write_fasta(path, records())


def _compute_selected_ani_to_indexes(config: dict[str, Any], viruses: list[dict[str, Any]], selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    virus_by_acc = {row["accession"]: row for row in viruses}
    query_rows = [virus_by_acc[row["accession"]] for row in selected if row["accession"] in virus_by_acc]
    test_accessions = {row["accession"] for row in selected if row["role"] == "test"}
    val_accessions = {row["accession"] for row in selected if row["role"] == "validation"}
    refs = {
        "all_human": viruses,
        "minus_test": [row for row in viruses if row["accession"] not in test_accessions],
        "minus_test_val": [row for row in viruses if row["accession"] not in test_accessions and row["accession"] not in val_accessions],
    }
    selected_role = {row["accession"]: row["role"] for row in selected}
    out: list[dict[str, Any]] = []
    sentinel = float(config["ani"].get("sentinel_below_floor", 60))
    coarse_bins = [[70, 75], [75, 80], [80, 85], [85, 90], [90, 95], [95, 97.5], [97.5, 99], [99, 99.9], [99.9, 100.0001]]
    for variant, ref_rows in refs.items():
        allow_self = variant == "all_human"
        hits = _run_skani_search(config, query_rows, ref_rows, f"selected_vs_{variant}", top_n=int(config["ani"].get("search_top_n", 20)), allow_self=allow_self)
        by_query = {row["query_accession"]: row for row in hits}
        for query in query_rows:
            hit = by_query.get(query["accession"])
            ani = float(hit["ani"]) if hit else sentinel
            out.append(
                {
                    "accession": query["accession"],
                    "role": selected_role.get(query["accession"], ""),
                    "index_variant": variant,
                    "nearest_accession": hit.get("reference_accession", "") if hit else "",
                    "ani": f"{ani:.4f}",
                    "ani_bin": ani_selection_bin(ani, coarse_bins),
                    "ani_status": "ok" if hit else "below_skani_floor",
                }
            )
    return out


def _annotate_selected_with_index_ani(selected_path: Path, ani_to_index_path: Path) -> None:
    selected = _read_csv(selected_path)
    by_key = {(row["accession"], row["index_variant"]): row for row in _read_csv(ani_to_index_path)}
    out = []
    for row in selected:
        minus_key = "minus_test" if row["role"] == "test" else "minus_test_val"
        ani_row = by_key.get((row["accession"], minus_key), {})
        out.append(
            {
                **row,
                "ani_to_nearest_index": ani_row.get("ani", row.get("selection_ani", "")),
                "ani_index_bin": ani_row.get("ani_bin", row.get("selection_ani_bin", "")),
                "nearest_index_accession": ani_row.get("nearest_accession", ""),
            }
        )
    _write_csv(selected_path, out, _selected_fields())


def _negative_control_rows(config: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    path = Path(config["inputs"]["characterization_split_assignments"])
    if not path.exists():
        raise RuntimeError(f"Missing characterization split assignments for negative controls: {path}")
    source_map = {
        "bacteria": {"bacteria"},
        "human": {"human"},
        "fungi": {"fungi"},
        "plant_organelle": {"plant_organelle"},
        "phage": {"phage"},
        "plant_virus": {"plant_virus"},
    }
    rows = [row for row in read_tsv(path) if row.get("fasta_path")]
    out: dict[str, list[dict[str, Any]]] = {}
    seed = int(config["project"]["seed"])
    limit = int(config["negative_controls"]["genomes_per_group"])
    for group in config["negative_controls"]["groups"]:
        candidates = [row for row in rows if row.get("source_class") in source_map[group]]
        out[group] = _deterministic_rows(candidates, limit, seed, group)
        _log(f"Negative control group {group}: selected {len(out[group])}/{len(candidates)} candidates")
    return out


def _generate_truth_and_prefixes(config: dict[str, Any], rows: list[dict[str, Any]], dataset: str, reads_dir: Path, viral: bool) -> tuple[Path, Path]:
    truth_path = reads_dir / f"{dataset}_truth.csv"
    fasta_path = reads_dir / f"{dataset}_prefixes.fasta"
    if truth_path.exists() and fasta_path.exists():
        print(f"Using existing reads for {dataset}: {truth_path}", flush=True)
        return truth_path, fasta_path
    truth_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        label = row.get("accession") or row.get("species") or f"row_{idx}"
        _log(f"[{dataset} {idx + 1}/{len(rows)}] badread for {label}")
        max_prefixes = _max_prefixes_for_dataset(config, dataset)
        reference_records = _badread_reference_records_for_row(config, row, dataset, idx, max_prefixes)
        if not reference_records:
            print(f"Skipping {dataset}/{row.get('accession', '')}: missing sequence", flush=True)
            continue
        fastq = _run_badread_for_reference_records(config, reference_records, dataset, idx, row)
        count = 0
        for read_idx, read_seq in enumerate(_iter_fastq_sequences(fastq)):
            if count >= max_prefixes:
                break
            for prefix_len in config["badread"]["prefix_lengths"]:
                prefix_len = int(prefix_len)
                if len(read_seq) < prefix_len:
                    continue
                read_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{dataset}|{row.get('accession')}|{idx}|{read_idx}|{prefix_len}"))
                truth_rows.append(_truth_row(row, dataset, read_id, read_seq[:prefix_len], prefix_len, viral=viral))
            count += 1
    _write_csv(truth_path, truth_rows, TRUTH_COLUMNS)
    _write_truth_fasta(fasta_path, truth_rows)
    print(f"Wrote {dataset}: {len(truth_rows)} prefixes", flush=True)
    return truth_path, fasta_path


def _truth_row(row: dict[str, Any], dataset: str, read_id: str, sequence: str, prefix_len: int, viral: bool) -> dict[str, Any]:
    return {
        "read_id": read_id,
        "dataset": dataset,
        "source_accession": row.get("accession", ""),
        "source_class": "target_viral" if viral else row.get("source_class", ""),
        "negative_group": "" if viral else _negative_group(row.get("source_class", "")),
        "species": row.get("species", "unknown"),
        "genus": row.get("genus", "unknown"),
        "family": row.get("family", "unknown"),
        "prefix_length": prefix_len,
        "ani_to_nearest_index": row.get("ani_to_nearest_index", row.get("selection_ani", "")),
        "ani_bin": row.get("ani_index_bin", row.get("selection_ani_bin", "")),
        "sequence": sequence.upper(),
    }


def _write_wastewater_mixture(config: dict[str, Any]) -> tuple[Path, Path]:
    reads_dir = Path(config["paths"]["reads_dir"])
    mix_truth = reads_dir / "wastewater_mixture_truth.csv"
    mix_fasta = reads_dir / "wastewater_mixture_prefixes.fasta"
    if mix_truth.exists() and mix_fasta.exists():
        return mix_truth, mix_fasta
    proportions = config["mixture"]["proportions"]
    total = int(config["mixture"]["total_reads"])
    source_files = {
        "viral_removed_test": reads_dir / "viral_test_truth.csv",
        "bacteria": reads_dir / "negative_bacteria_truth.csv",
        "human": reads_dir / "negative_human_truth.csv",
        "fungi": reads_dir / "negative_fungi_truth.csv",
        "plant_organelle": reads_dir / "negative_plant_organelle_truth.csv",
        "phage": reads_dir / "negative_phage_truth.csv",
        "plant_virus": reads_dir / "negative_plant_virus_truth.csv",
    }
    rng = random.Random(int(config["project"]["seed"]))
    out_rows: list[dict[str, Any]] = []
    for category, proportion in proportions.items():
        path = source_files[category]
        if not path.exists():
            print(f"Mixture category {category} skipped, missing {path}", flush=True)
            continue
        rows = _read_csv(path)
        if not rows:
            continue
        n = int(round(total * float(proportion)))
        _log(f"Mixture category {category}: sampling {n} reads from {len(rows)} available prefixes")
        for idx in range(n):
            row = dict(rng.choice(rows))
            row["read_id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, f"mixture|{category}|{idx}|{row['read_id']}"))
            row["dataset"] = "wastewater_mixture"
            out_rows.append(row)
    _write_csv(mix_truth, out_rows, TRUTH_COLUMNS)
    _write_truth_fasta(mix_fasta, out_rows)
    _log(f"Wrote wastewater mixture: {mix_truth} ({len(out_rows)} prefixes)")
    return mix_truth, mix_fasta


def _load_tuning_truth(config: dict[str, Any]) -> list[dict[str, Any]]:
    reads_dir = Path(config["paths"]["reads_dir"])
    rows = _read_csv(reads_dir / "viral_validation_truth.csv")
    negative_all = reads_dir / "negative_all_truth.csv"
    if negative_all.exists():
        rows.extend(_read_csv(negative_all))
    if not rows:
        raise RuntimeError("No validation tuning reads found. Run script 29 first.")
    return rows


def _binary_metrics(truth_rows: list[dict[str, Any]], alignments: dict[str, dict[str, Any]], mapq: int) -> dict[str, Any]:
    viral = [row for row in truth_rows if row.get("source_class") == "target_viral"]
    background = [row for row in truth_rows if row.get("source_class") != "target_viral"]
    viral_kept = sum(_mapped_decision(row["read_id"], alignments, mapq) for row in viral)
    background_rejected = sum(1 - _mapped_decision(row["read_id"], alignments, mapq) for row in background)
    viral_recall = viral_kept / len(viral) if viral else 0.0
    background_rejection = background_rejected / len(background) if background else 0.0
    return {
        "viral_recall": f"{viral_recall:.6f}",
        "background_rejection": f"{background_rejection:.6f}",
        "score": f"{0.7 * viral_recall + 0.3 * background_rejection:.6f}",
        "n_viral": len(viral),
        "n_background": len(background),
    }


def _select_minimap2_params(config: dict[str, Any], rows: list[dict[str, Any]], index_variant: str) -> dict[str, Any]:
    part = [row for row in rows if row["index_variant"] == index_variant]
    min_rejection = float(config["minimap2"].get("min_background_rejection", 0.99))
    eligible = [row for row in part if float(row["background_rejection"]) >= min_rejection]
    if eligible:
        best = max(eligible, key=lambda row: (float(row["viral_recall"]), float(row["background_rejection"]), -int(row["k"]), -int(row["w"]), -int(row["mapq_threshold"])))
        rule = f"max_viral_recall_with_background_rejection_ge_{min_rejection}"
    else:
        best = max(part, key=lambda row: (float(row["score"]), float(row["viral_recall"]), float(row["background_rejection"])))
        rule = "fallback_weighted_score"
    return {**best, "selection_rule": rule}


def _prediction_rows(truth_rows: list[dict[str, Any]], alignments: dict[str, dict[str, Any]], index_variant: str, k: int, w: int, mapq: int) -> list[dict[str, Any]]:
    out = []
    for row in truth_rows:
        read_id = row["read_id"]
        aln = alignments.get(read_id, {})
        mapped = bool(aln)
        read_mapq = int(aln.get("mapq", 0))
        out.append(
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
            }
        )
    return out


def _mapping_speed_row(
    index_variant: str,
    dataset: str,
    k: int,
    w: int,
    mapq: int,
    num_reads: int,
    num_bases: int,
    seconds: float,
) -> dict[str, Any]:
    reads_per_second = num_reads / seconds if seconds > 0 else 0.0
    bases_per_second = num_bases / seconds if seconds > 0 else 0.0
    ms_per_read = 1000.0 / reads_per_second if reads_per_second > 0 else 0.0
    return {
        "index_variant": index_variant,
        "dataset": dataset,
        "k": k,
        "w": w,
        "mapq_threshold": mapq,
        "num_reads": num_reads,
        "num_bases": num_bases,
        "mapping_seconds": f"{seconds:.6f}",
        "reads_per_second": f"{reads_per_second:.3f}",
        "bases_per_second": f"{bases_per_second:.3f}",
        "estimated_ms_per_read": f"{ms_per_read:.6f}",
    }


def _viral_recall_by_ani(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out = []
    for key, group in _group(rows, ["index_variant", "prefix_length", "ani_bin"]).items():
        viral = [row for row in group if row.get("source_class") == "target_viral" and row.get("dataset") == "viral_test"]
        if not viral:
            continue
        recall = sum(int(row["decision"]) for row in viral) / len(viral)
        out.append({"index_variant": key[0], "prefix_length": key[1], "ani_bin": key[2], "n": len(viral), "viral_recall": f"{recall:.6f}"})
    return sorted(out, key=lambda row: (row["index_variant"], int(row["prefix_length"]), _bin_sort_key(row["ani_bin"])))


def _background_rejection_by_group(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out = []
    negatives = [
        row
        for row in rows
        if row.get("source_class") != "target_viral" and row.get("dataset", "").startswith("negative_")
    ]
    for key, group in _group(negatives, ["index_variant", "prefix_length", "negative_group"]).items():
        rejection = sum(1 - int(row["decision"]) for row in group) / len(group) if group else 0.0
        out.append({"index_variant": key[0], "prefix_length": key[1], "negative_group": key[2], "n": len(group), "background_rejection": f"{rejection:.6f}"})
    return sorted(out, key=lambda row: (row["index_variant"], int(row["prefix_length"]), row["negative_group"]))


def _wastewater_enrichment(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out = []
    mixture = [row for row in rows if row.get("dataset") == "wastewater_mixture"]
    for key, group in _group(mixture, ["index_variant", "prefix_length"]).items():
        viral = [row for row in group if row.get("source_class") == "target_viral"]
        total_input = len(group)
        viral_input = len(viral)
        total_kept = sum(int(row["decision"]) for row in group)
        viral_kept = sum(int(row["decision"]) for row in viral)
        before = viral_input / total_input if total_input else 0.0
        after = viral_kept / total_kept if total_kept else 0.0
        enrichment = after / before if before else 0.0
        recall = viral_kept / viral_input if viral_input else 0.0
        out.append(
            {
                "index_variant": key[0],
                "prefix_length": key[1],
                "viral_input": viral_input,
                "viral_kept": viral_kept,
                "total_input": total_input,
                "total_kept": total_kept,
                "viral_fraction_before": f"{before:.8f}",
                "viral_fraction_after": f"{after:.8f}",
                "enrichment_factor": f"{enrichment:.6f}",
                "viral_recall": f"{recall:.6f}",
            }
        )
    return sorted(out, key=lambda row: (row["index_variant"], int(row["prefix_length"])))


def _read_optional_csv(path: str | Path) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists():
        return []
    return _read_csv(path)


def _adaptive_sampling_poc_summary(
    enrichment: list[dict[str, Any]],
    background: list[dict[str, Any]],
    speed: list[dict[str, str]],
) -> list[dict[str, Any]]:
    background_by_key: dict[tuple[str, int], float] = {}
    for key, group in _group(background, ["index_variant", "prefix_length"]).items():
        total_n = sum(int(row.get("n", 0)) for row in group)
        rejected = sum(float(row["background_rejection"]) * int(row.get("n", 0)) for row in group)
        background_by_key[(key[0], int(key[1]))] = rejected / total_n if total_n else 0.0

    speed_by_variant = {row["index_variant"]: row for row in speed if row.get("dataset") == "wastewater_mixture"}
    out: list[dict[str, Any]] = []
    for row in enrichment:
        prefix_length = int(row["prefix_length"])
        viral_recall = float(row["viral_recall"])
        total_input = int(row["total_input"])
        total_kept = int(row["total_kept"])
        speed_row = speed_by_variant.get(row["index_variant"], {})
        out.append(
            {
                "index_variant": row["index_variant"],
                "prefix_length": prefix_length,
                "viral_recall": f"{viral_recall:.6f}",
                "false_viral_rejection_rate": f"{1.0 - viral_recall:.6f}",
                "background_rejection": f"{background_by_key.get((row['index_variant'], prefix_length), 0.0):.6f}",
                "viral_fraction_before": row["viral_fraction_before"],
                "viral_fraction_after": row["viral_fraction_after"],
                "enrichment_factor": row["enrichment_factor"],
                "total_kept_fraction": f"{(total_kept / total_input) if total_input else 0.0:.8f}",
                "reads_per_second": speed_row.get("reads_per_second", ""),
                "estimated_ms_per_read": speed_row.get("estimated_ms_per_read", ""),
            }
        )
    return sorted(out, key=lambda row: (row["index_variant"], int(row["prefix_length"])))


def _plot_ani_benchmark(
    config: dict[str, Any],
    viral_recall: list[dict[str, Any]],
    background: list[dict[str, Any]],
    enrichment: list[dict[str, Any]],
    speed: list[dict[str, str]],
    suffix: str = "",
) -> dict[str, Path]:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping ANI benchmark plots.", flush=True)
        return {}
    fig_dir = ensure_dir(Path(config["paths"]["results_dir"]) / "figures")
    fig1 = fig_dir / f"fig1_viral_recall_by_ani{_policy_file_suffix(suffix)}.png"
    fig2 = fig_dir / f"fig2_background_rejection{_policy_file_suffix(suffix)}.png"
    fig3 = fig_dir / f"fig3_wastewater_enrichment{_policy_file_suffix(suffix)}.png"
    _plot_viral_recall(viral_recall, fig1, plt)
    _plot_background(background, fig2, plt)
    _plot_enrichment(enrichment, fig3, plt)
    key_suffix = _output_key_suffix(suffix)
    outputs = {
        f"fig1_viral_recall_by_ani{key_suffix}": fig1,
        f"fig2_background_rejection{key_suffix}": fig2,
        f"fig3_wastewater_enrichment{key_suffix}": fig3,
    }
    if not suffix:
        fig4 = fig_dir / "fig4_operational_speed.png"
        _plot_operational_speed(speed, fig4, plt)
        outputs["fig4_operational_speed"] = fig4
    return outputs


def _plot_viral_recall(rows: list[dict[str, Any]], output: Path, plt: Any) -> None:
    prefixes = sorted({int(row["prefix_length"]) for row in rows})
    fig, axes = plt.subplots(1, max(1, len(prefixes)), figsize=(4.3 * max(1, len(prefixes)), 4), sharey=True, squeeze=False)
    for ax, prefix in zip(axes[0], prefixes):
        part = [row for row in rows if int(row["prefix_length"]) == prefix]
        bins = sorted({row["ani_bin"] for row in part}, key=_bin_sort_key)
        for variant in sorted({row["index_variant"] for row in part}):
            by_bin = {row["ani_bin"]: row for row in part if row["index_variant"] == variant}
            ax.plot(bins, [float(by_bin[b]["viral_recall"]) if b in by_bin else float("nan") for b in bins], marker="o", label=variant)
        ax.set_title(f"{prefix} bp")
        ax.set_xlabel("ANI bin")
        ax.set_ylim(-0.03, 1.03)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(True, alpha=0.25)
    axes[0][0].set_ylabel("viral recall")
    axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def _plot_background(rows: list[dict[str, Any]], output: Path, plt: Any) -> None:
    prefixes = sorted({int(row["prefix_length"]) for row in rows})
    fig, axes = plt.subplots(1, max(1, len(prefixes)), figsize=(4.3 * max(1, len(prefixes)), 4), sharey=True, squeeze=False)
    for ax, prefix in zip(axes[0], prefixes):
        part = [row for row in rows if int(row["prefix_length"]) == prefix]
        groups = sorted({row["negative_group"] for row in part})
        variants = sorted({row["index_variant"] for row in part})
        width = 0.8 / max(1, len(variants))
        for idx, variant in enumerate(variants):
            by_group = {row["negative_group"]: row for row in part if row["index_variant"] == variant}
            x = [i + idx * width for i in range(len(groups))]
            ax.bar(x, [float(by_group[g]["background_rejection"]) if g in by_group else 0.0 for g in groups], width=width, label=variant)
        ax.set_title(f"{prefix} bp")
        ax.set_xticks([i + width * (len(variants) - 1) / 2 for i in range(len(groups))])
        ax.set_xticklabels(groups, rotation=35, ha="right")
        ax.grid(True, axis="y", alpha=0.25)
    axes[0][0].set_ylabel("background rejection")
    axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def _plot_enrichment(rows: list[dict[str, Any]], output: Path, plt: Any) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    prefixes = sorted({int(row["prefix_length"]) for row in rows})
    variants = sorted({row["index_variant"] for row in rows})
    width = 0.8 / max(1, len(variants))

    panels = [
        ("enrichment_factor", "fold enrichment", 1.0),
        ("viral_recall", "viral recall", None),
        ("total_kept_fraction", "total kept fraction", None),
    ]
    enriched_rows = []
    for row in rows:
        total_input = int(row["total_input"])
        total_kept = int(row["total_kept"])
        enriched_rows.append({**row, "total_kept_fraction": f"{(total_kept / total_input) if total_input else 0.0:.8f}"})

    for ax, (metric, ylabel, baseline) in zip(axes, panels):
        for idx, variant in enumerate(variants):
            by_prefix = {int(row["prefix_length"]): row for row in enriched_rows if row["index_variant"] == variant}
            x = [i + idx * width for i in range(len(prefixes))]
            ax.bar(x, [float(by_prefix[p][metric]) if p in by_prefix else 0.0 for p in prefixes], width=width, label=variant)
        if baseline is not None:
            ax.axhline(baseline, color="0.25", linestyle="--", linewidth=0.9)
        ax.set_xticks([i + width * (len(variants) - 1) / 2 for i in range(len(prefixes))])
        ax.set_xticklabels([str(p) for p in prefixes])
        ax.set_xlabel("prefix length")
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.25)
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def _plot_operational_speed(rows: list[dict[str, str]], output: Path, plt: Any) -> None:
    wastewater = [row for row in rows if row.get("dataset") == "wastewater_mixture"]
    if not wastewater:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.text(0.5, 0.5, "No operational speed table found.\nRerun script 31 to collect speed.", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(output, dpi=220)
        plt.close(fig)
        return

    variants = sorted({row["index_variant"] for row in wastewater})
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    reads_per_second = {row["index_variant"]: float(row["reads_per_second"]) for row in wastewater}
    ms_per_read = {row["index_variant"]: float(row["estimated_ms_per_read"]) for row in wastewater}
    x = list(range(len(variants)))
    axes[0].bar(x, [reads_per_second[variant] for variant in variants])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(variants, rotation=20, ha="right")
    axes[0].set_ylabel("reads per second")
    axes[0].set_title("wastewater mixture")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[1].bar(x, [ms_per_read[variant] for variant in variants])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(variants, rotation=20, ha="right")
    axes[1].set_ylabel("estimated ms/read")
    axes[1].set_title("batch-throughput estimate")
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def _run_skani_search(
    config: dict[str, Any],
    query_rows: list[dict[str, Any]],
    ref_rows: list[dict[str, Any]],
    label: str,
    top_n: int,
    allow_self: bool,
) -> list[dict[str, Any]]:
    require_tools(config, ["skani"])
    cache = ensure_dir(Path(config["paths"]["cache_dir"]) / "skani" / label)
    query_fastas, query_map = _row_fastas(config, query_rows, cache / "query_fastas")
    ref_fastas, ref_map = _row_fastas(config, ref_rows, cache / "ref_fastas")
    if not query_fastas or not ref_fastas:
        return []
    _log(f"[skani {label}] queries={len(query_fastas)} references={len(ref_fastas)} top_n={top_n}")
    query_list = cache / f"query_{_paths_digest(query_fastas)}.txt"
    ref_list = cache / f"ref_{_paths_digest(ref_fastas)}.txt"
    db_dir = cache / f"ref_db_{_paths_digest(ref_fastas)}"
    out = cache / f"query_{_paths_digest(query_fastas)}_ref_{_paths_digest(ref_fastas)}_n{top_n}.tsv"
    _write_path_list(query_list, query_fastas)
    _write_path_list(ref_list, ref_fastas)
    skani = config["tools"].get("skani", "skani")
    threads = str(int(config["ani"].get("threads", 8)))
    if not db_dir.exists():
        _log(f"[skani {label}] sketching reference DB -> {db_dir}")
        subprocess.run([skani, "sketch", "-l", str(ref_list), "-o", str(db_dir), "-t", threads], check=True, env=tool_env(_as_characterization_config(config)))
    else:
        _log(f"[skani {label}] using cached reference DB: {db_dir}")
    if not out.exists():
        _log(f"[skani {label}] running search -> {out}")
        cmd = [
            skani,
            "search",
            "-d",
            str(db_dir),
            "--ql",
            str(query_list),
            "-n",
            str(top_n),
            "-s",
            str(config["ani"].get("search_screen_identity", 60)),
            "--min-af",
            str(config["ani"].get("search_min_af", 0)),
            "-t",
            threads,
            "-o",
            str(out),
        ]
        subprocess.run(cmd, check=True, env=tool_env(_as_characterization_config(config)))
    else:
        _log(f"[skani {label}] using cached search output: {out}")
    return _parse_skani_hits(out, query_map, ref_map, allow_self=allow_self)


def _parse_skani_hits(path: Path, query_map: dict[str, str], ref_map: dict[str, str], allow_self: bool) -> list[dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            query_acc = _lookup_skani_accession(row, ["Query_file", "Query", "query_file", "query"], query_map)
            ref_acc = _lookup_skani_accession(row, ["Ref_file", "Reference_file", "Ref", "ref_file", "reference"], ref_map)
            if not query_acc or not ref_acc:
                continue
            if not allow_self and query_acc == ref_acc:
                continue
            try:
                ani = float(row.get("ANI", row.get("ani", "")))
            except ValueError:
                continue
            old = best.get(query_acc)
            if old is None or ani > float(old["ani"]):
                best[query_acc] = {"query_accession": query_acc, "reference_accession": ref_acc, "ani": ani}
    return list(best.values())


def _row_fastas(config: dict[str, Any], rows: list[dict[str, Any]], out_dir: Path) -> tuple[list[Path], dict[str, str]]:
    ensure_dir(out_dir)
    paths: list[Path] = []
    mapping: dict[str, str] = {}
    for row in rows:
        sequence = _load_row_sequence(row)
        if not sequence:
            continue
        accession = row["accession"]
        path = out_dir / f"{accession}.fa"
        if not path.exists():
            write_fasta(path, [(accession, sequence)])
        paths.append(path)
        for key in {str(path.resolve()), path.name, path.stem}:
            mapping[key] = accession
    return paths, mapping


def _max_prefixes_for_dataset(config: dict[str, Any], dataset: str) -> int:
    key = "viral_test" if dataset == "viral_test" else "viral_validation" if dataset == "viral_validation" else "negative"
    return int(config["badread"]["max_prefixes_per_genome"][key])


def _badread_reference_records_for_row(
    config: dict[str, Any],
    row: dict[str, Any],
    dataset: str,
    index: int,
    max_prefixes: int,
) -> list[tuple[str, str]]:
    """Build a compact deterministic reference for badread.

    badread's coverage mode scales with the reference length. For large controls
    such as human chromosomes, simulating 30x over the whole reference is wasteful
    because this benchmark keeps only a small capped number of reads per genome.
    This helper uses the full sequence for small references and deterministic
    windows for large references.
    """
    fasta_path = row.get("fasta_path", "")
    if not fasta_path:
        return []

    try:
        fasta_index = load_or_build_fasta_index(fasta_path, config["badread"].get("index_cache_dir"))
        record = _select_fasta_index_record(row, fasta_index)
        if record is None:
            return []
        return _badread_reference_windows(config, row, fasta_path, record, dataset, index, max_prefixes)
    except Exception as exc:
        _log(f"  FASTA random access unavailable for {row.get('accession', '')}; falling back to sequential load ({exc})")
        sequence = _load_row_sequence(row)
        if not sequence:
            return []
        return [(str(row.get("accession") or row.get("sequence_id") or f"{dataset}_{index}"), sequence)]


def _select_fasta_index_record(row: dict[str, Any], fasta_index: dict[str, FastaIndexRecord]) -> FastaIndexRecord | None:
    sequence_id = row.get("sequence_id", "")
    if sequence_id and sequence_id in fasta_index:
        return fasta_index[sequence_id]
    accession = row.get("accession", "")
    if accession:
        normalized = normalize_accession(accession)
        for record_id, record in fasta_index.items():
            if normalize_accession(record_id) == normalized:
                return record
    if fasta_index:
        return next(iter(fasta_index.values()))
    return None


def _badread_reference_windows(
    config: dict[str, Any],
    row: dict[str, Any],
    fasta_path: str,
    record: FastaIndexRecord,
    dataset: str,
    index: int,
    max_prefixes: int,
) -> list[tuple[str, str]]:
    cfg = config["badread"]
    max_prefix_len = max(int(length) for length in cfg["prefix_lengths"])
    length_mean = int(cfg.get("length_mean", 6000))
    coverage = max(float(cfg.get("coverage", 30)), 1.0)
    safety = float(cfg.get("reference_window_safety_factor", 3.0))
    requested_bases = int((max_prefixes * length_mean / coverage) * safety)
    configured_bases = int(cfg.get("reference_window_bases", 250000))
    target_bases = max(requested_bases, configured_bases, max_prefix_len * 20)
    target_bases = min(record.length, target_bases)

    if record.length <= target_bases:
        sequence = fetch_fasta_subsequence(fasta_path, record, 0, record.length)
        _log(f"  badread reference: full {record.record_id} ({len(sequence)} bp)")
        return [(record.record_id, sequence)] if sequence else []

    window_count = max(1, int(cfg.get("reference_window_count", 4)))
    window_size = max(max_prefix_len * 10, target_bases // window_count)
    window_size = min(record.length, window_size)
    rng = random.Random(f"{config['project']['seed']}|{dataset}|{index}|{row.get('accession', '')}|{record.record_id}")
    records: list[tuple[str, str]] = []
    for window_idx in range(window_count):
        if record.length <= window_size:
            start = 0
        else:
            start = rng.randint(0, record.length - window_size)
        end = start + window_size
        sequence = fetch_fasta_subsequence(fasta_path, record, start, end)
        if sequence:
            records.append((f"{record.record_id}_window{window_idx + 1}_{start}_{end}", sequence))
    total_bases = sum(len(sequence) for _, sequence in records)
    _log(f"  badread reference: {len(records)} windows from {record.record_id} ({total_bases} bp of {record.length} bp)")
    return records


def _load_row_sequence(row: dict[str, Any]) -> str:
    fasta_path = row.get("fasta_path", "")
    sequence_id = row.get("sequence_id", "")
    if not fasta_path:
        return ""
    for record in iter_fasta(fasta_path):
        if sequence_id and record.record_id == sequence_id:
            return record.sequence
        if row.get("accession") and normalize_accession(record.record_id) == row.get("accession"):
            return record.sequence
    return ""


def _run_badread_for_reference_records(
    config: dict[str, Any],
    records: list[tuple[str, str]],
    dataset: str,
    index: int,
    row: dict[str, Any],
) -> Path:
    cfg = config["badread"]
    tmp_root = ensure_dir(Path(config["paths"]["cache_dir"]) / "badread_tmp" / dataset)
    digest_input = "|".join(
        [
            dataset,
            str(index),
            str(row.get("accession", "")),
            str(cfg.get("coverage", "")),
            str(cfg.get("length_mean", "")),
            str(cfg.get("length_stdev", "")),
            str(cfg.get("identity_mean", "")),
            str(cfg.get("identity_max", "")),
            str(cfg.get("identity_stdev", "")),
            str(cfg.get("reference_window_bases", "")),
            str(cfg.get("reference_window_count", "")),
            ",".join(f"{name}:{len(sequence)}:{sequence[:24]}" for name, sequence in records),
        ]
    )
    digest = hashlib.blake2b(digest_input.encode("utf-8"), digest_size=16).hexdigest()
    out_fastq = tmp_root / f"{digest}.fastq"
    if out_fastq.exists():
        _log(f"  using cached badread FASTQ: {out_fastq}")
        return out_fastq
    with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
        ref = Path(tmp) / "reference.fa"
        write_fasta(ref, records)
        _log(f"  running badread on {sum(len(sequence) for _, sequence in records)} reference bp")
        cmd = [
            config["tools"].get("badread", "badread"),
            "simulate",
            "--reference",
            str(ref),
            "--quantity",
            f"{cfg['coverage']}x",
            "--length",
            f"{cfg['length_mean']},{cfg['length_stdev']}",
            "--identity",
            f"{cfg['identity_mean']},{cfg['identity_max']},{cfg['identity_stdev']}",
            "--seed",
            str(int(cfg.get("seed", config["project"]["seed"])) + index),
        ]
        if cfg.get("error_model"):
            cmd.extend(["--error_model", str(cfg["error_model"])])
        with open(out_fastq, "w", encoding="utf-8") as handle:
            subprocess.run(cmd, stdout=handle, stderr=subprocess.PIPE, text=True, check=True, env=tool_env(_as_characterization_config(config)))
    return out_fastq


def _iter_fastq_sequences(path: Path) -> Iterable[str]:
    with open(path, "r", encoding="utf-8") as handle:
        while True:
            header = handle.readline()
            if not header:
                break
            seq = handle.readline().strip()
            handle.readline()
            handle.readline()
            if seq:
                yield seq


def _mapped_decision(read_id: str, alignments: dict[str, dict[str, Any]], mapq: int) -> int:
    aln = alignments.get(read_id, {})
    return int(bool(aln) and int(aln.get("mapq", 0)) >= int(mapq))


def _write_truth_fasta(path: Path, rows: list[dict[str, Any]]) -> None:
    write_fasta(path, ((row["read_id"], row["sequence"]) for row in rows if row.get("read_id") and row.get("sequence")))


def _write_csv(path: str | Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def _count_csv_rows(path: str | Path) -> int:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return max(0, sum(1 for _line in handle) - 1)


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _virus_fields() -> list[str]:
    return ["accession", "sequence_id", "species", "genus", "family", "host", "molecule_type", "length", "fasta_path"]


def _selected_fields() -> list[str]:
    return _virus_fields() + [
        "role",
        "selection_ani",
        "selection_ani_bin",
        "nearest_neighbor_accession",
        "ani_to_nearest_index",
        "ani_index_bin",
        "nearest_index_accession",
    ]


def _as_characterization_config(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "inputs": config.get("inputs", {}),
        "tools": config.get("tools", {}),
        "tool_cache": config.get("tool_cache", {}),
        "paths": {"cache_dir": config["paths"].get("cache_dir", ".cache/viral_poc")},
        "genome_pool_resolution": {"require_virus_host_db": True},
    }


def _write_path_list(path: Path, paths: list[Path]) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as handle:
        for item in paths:
            handle.write(f"{item}\n")


def _paths_digest(paths: list[Path]) -> str:
    text = "\n".join(str(path.resolve()) for path in sorted(paths))
    return hashlib.blake2b(text.encode("utf-8"), digest_size=12).hexdigest()


def _lookup_skani_accession(row: dict[str, str], names: list[str], mapping: dict[str, str]) -> str:
    lowered = {key.lower(): value for key, value in row.items()}
    value = ""
    for name in names:
        value = lowered.get(name.lower(), "")
        if value:
            break
    if not value:
        return ""
    path = Path(value)
    for key in [str(path.resolve()), path.name, path.stem, value]:
        if key in mapping:
            return mapping[key]
    return normalize_accession(path.stem)


def _deterministic_rows(rows: list[dict[str, str]], limit: int, seed: int, salt: str) -> list[dict[str, str]]:
    if len(rows) <= limit:
        return sorted(rows, key=lambda row: (row.get("accession", ""), row.get("sequence_id", "")))
    rng_seed = int.from_bytes(hashlib.blake2b(f"{seed}|{salt}".encode("utf-8"), digest_size=8).digest(), "big")
    rng = random.Random(rng_seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    return sorted(shuffled[:limit], key=lambda row: (row.get("accession", ""), row.get("sequence_id", "")))


def _negative_group(source_class: str) -> str:
    if source_class == "plant_organelle":
        return "plant_organelle"
    if source_class == "phage":
        return "phage"
    return source_class


def _bin_label(left: float | int | str, right: float | int | str) -> str:
    return f"{_fmt_bin_edge(left)}-{_fmt_bin_edge(right)}"


def _fmt_bin_edge(value: float | int | str) -> str:
    numeric = float(value)
    return str(int(numeric)) if numeric.is_integer() else str(numeric)


def _bin_sort_key(label: str) -> float:
    try:
        return float(label.split("-", 1)[0])
    except ValueError:
        return 999.0


def _group(rows: Iterable[dict[str, Any]], keys: list[str]) -> dict[tuple[str, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(str(row.get(key, "")) for key in keys)].append(row)
    return grouped


def _log(message: str) -> None:
    print(f"[ani-benchmark] {message}", flush=True)
