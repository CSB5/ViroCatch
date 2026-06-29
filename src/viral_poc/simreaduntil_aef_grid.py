from __future__ import annotations

import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Iterable

import numpy as np

from .ani_checkv_fast_benchmark import load_checkv_fast_config
from .ani_fast_benchmark import _save_fast_paper_figure
from .simreaduntil_virocatch import (
    CLASSIFIER_MODE_LABELS,
    _channel_condition_map,
    _condition_for_channel,
    _existing_plain_or_gzip,
    _read_action_rows,
    _read_delimited_rows,
    _read_json_path,
    _read_tsv_path,
    _source_from_read_id,
    apply_simreaduntil_cli_overrides,
    classifier_metric_over_time_rows,
    prepared_stage_status,
    run_stage_status,
)
from .utils import ensure_dir, load_config


SPIKE_SELECTION_FIELDS = ["ani_bin", "selection_rank", "accession", "role", "length", "species"]
GRID_COMMAND_FIELDS = ["ani_bin", "spike_accession", "prevalence", "seed", "method", "prepared_root", "run_root", "unit_config"]
GRID_STATUS_FIELDS = [*GRID_COMMAND_FIELDS, "prepared_status", "run_status", "action", "details"]
EXCLUDED_RUN_FIELDS = ["run_root", "reason"]
STATUS_SUMMARY_FIELDS = ["metric", "count"]
AEF_REPLICATE_FIELDS = [
    "ani_bin",
    "spike_accession",
    "spike_species",
    "spike_length",
    "prevalence",
    "seed",
    "method",
    "final_time_bin",
    "common_control_total_bases",
    "common_control_spike_bases",
    "common_control_used_pseudocount",
    "common_control_spike_fraction",
    "ads_total_bases",
    "ads_spike_bases",
    "ads_spike_fraction",
    "common_control_aef",
    "log2_common_control_aef",
    "mean_log2_common_control_aef_over_time",
    "log2_common_control_aef_auc_1h",
    "common_control_aef_auc_1h",
    "spike_reference_bases",
    "final_spike_coverage",
    "evaluated_reads",
    "tp",
    "fp",
    "tn",
    "fn",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "prepared_root",
    "run_root",
]
AEF_TIME_FIELDS = [
    "ani_bin",
    "spike_accession",
    "prevalence",
    "seed",
    "method",
    "time_bin",
    "common_control_total_bases",
    "common_control_spike_bases",
    "common_control_used_pseudocount",
    "common_control_spike_fraction",
    "ads_total_bases",
    "ads_spike_bases",
    "ads_spike_fraction",
    "common_control_aef",
    "log2_common_control_aef",
]
AEF_AGG_FIELDS = [
    "ani_bin",
    "prevalence",
    "method",
    "n",
    "mean_log2_common_control_aef",
    "median_log2_common_control_aef",
    "q25_log2_common_control_aef",
    "q75_log2_common_control_aef",
    "median_common_control_aef",
    "mean_log2_common_control_aef_auc_1h",
    "median_log2_common_control_aef_auc_1h",
    "mean_common_control_aef_auc_1h",
    "median_common_control_aef_auc_1h",
    "median_final_spike_coverage",
    "median_precision",
    "median_f1",
    "median_fp",
]
BOOTSTRAP_FIELDS = [
    "ani_bin",
    "prevalence",
    "method_a",
    "method_b",
    "paired_n",
    "mean_delta_log2_aef",
    "median_delta_log2_aef",
    "ci95_low",
    "ci95_high",
    "prob_delta_gt_0",
]
PORE_TIME_FIELDS = [
    "ani_bin",
    "spike_accession",
    "prevalence",
    "spike_in_percent",
    "seed",
    "method",
    "time_bin",
    "condition",
    "active_pores",
    "unblock_actions",
    "stop_receiving_actions",
    "run_root",
]
OVERALL_AUC_SUMMARY_FIELDS = [
    "prevalence",
    "spike_in_percent",
    "window",
    "window_seconds",
    "method",
    "n",
    "median_log2_common_control_aef_auc",
    "mean_log2_common_control_aef_auc",
    "q25_log2_common_control_aef_auc",
    "q75_log2_common_control_aef_auc",
    "median_common_control_aef_auc",
]
OVERALL_WIN_RATE_FIELDS = [
    "prevalence",
    "spike_in_percent",
    "window",
    "window_seconds",
    "method",
    "paired_units",
    "wins",
    "win_rate",
]
SELECTED_AUC_PAIRWISE_STATS_FIELDS = [
    "prevalence",
    "spike_in_percent",
    "window",
    "window_seconds",
    "method_a",
    "method_b",
    "n_genomes",
    "wins_a",
    "wins_b",
    "ties",
    "median_delta_a_minus_b",
    "mean_delta_a_minus_b",
    "bootstrap_ci95_low_median_delta",
    "bootstrap_ci95_high_median_delta",
    "p_one_sided_sign_test_a_gt_b",
    "significance",
]
CLAIM_FIGURE_WINDOWS = ("30m", "1h")
CLAIM_FIGURE_BOX_CENTERS = {"30m": 1.0, "1h": 2.20}
CLAIM_FIGURE_BOX_OFFSET_STEP = 0.39
CLAIM_FIGURE_BOX_WIDTH = 0.36
CLAIM_FIGURE_WIDTH_RATIOS = (1.0, 1.0, 1.0)
CLAIM_FIGURE_STATS_ONLY_X_TICK_LABEL_SIZE = 13
CLAIM_FIGURE_STATS_ONLY_Y_TICK_LABEL_SIZE = 10
CLAIM_FIGURE_STATS_ONLY_LEGEND_FONT_SIZE = 17
CLAIM_FIGURE_STATS_ONLY_SPINE_WIDTH = 1.7


def grid_output_root(config: dict[str, Any]) -> Path:
    return Path(config["outputs"]["root"])


def load_grid_base_config(config: dict[str, Any]) -> dict[str, Any]:
    return load_config(config["base_config"])


def selected_spike_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    base_config = load_grid_base_config(config)
    minimap2_config = load_checkv_fast_config(base_config["inputs"]["minimap2_config"])
    rows = _read_delimited_rows(Path(minimap2_config["paths"]["selected_genomes_csv"]))
    return select_spikes_by_ani(
        rows,
        list(config["grid"]["ani_bins"]),
        role=str(config["grid"].get("spike_role", "test")),
        per_bin=int(config["grid"].get("spikes_per_bin", 3)),
    )


def select_spikes_by_ani(rows: Iterable[dict[str, str]], ani_bins: list[str], *, role: str, per_bin: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ani_bin in ani_bins:
        candidates = [
            row
            for row in rows
            if row.get("ani_index_bin") == ani_bin and row.get("role") == role
        ]
        candidates.sort(key=lambda row: (-_int_value(row.get("length", 0)), row.get("accession", "")))
        if not candidates:
            raise RuntimeError(f"No {role} spike candidates found for ANI bin {ani_bin}")
        for idx, row in enumerate(_longest_median_shortest(candidates, per_bin), start=1):
            out.append(
                {
                    "ani_bin": ani_bin,
                    "selection_rank": idx,
                    "accession": row.get("accession", ""),
                    "role": row.get("role", ""),
                    "length": _int_value(row.get("length", 0)),
                    "species": row.get("species", ""),
                    "fasta_path": row.get("fasta_path", ""),
                }
            )
    return out


def _longest_median_shortest(candidates: list[dict[str, str]], per_bin: int) -> list[dict[str, str]]:
    if per_bin <= 0:
        return []
    if len(candidates) <= per_bin:
        return list(candidates)
    selected: list[dict[str, str]] = []
    seen: set[str] = set()
    for index in [0, len(candidates) // 2, len(candidates) - 1]:
        row = candidates[index]
        accession = row.get("accession", "")
        if accession not in seen:
            selected.append(row)
            seen.add(accession)
        if len(selected) == per_bin:
            return selected
    for row in candidates:
        accession = row.get("accession", "")
        if accession not in seen:
            selected.append(row)
            seen.add(accession)
        if len(selected) == per_bin:
            break
    return selected


def grid_unit_rows(config: dict[str, Any], spikes: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    spikes = spikes or selected_spike_rows(config)
    root = grid_output_root(config)
    units: list[dict[str, Any]] = []
    for spike in spikes:
        for prevalence in config["grid"]["prevalences"]:
            for seed in config["grid"]["seeds"]:
                unit_slug = grid_unit_slug(spike["ani_bin"], spike["accession"], float(prevalence), int(seed))
                units.append(
                    {
                        **spike,
                        "prevalence": float(prevalence),
                        "seed": int(seed),
                        "unit_slug": unit_slug,
                        "prepared_root": str(root / "prepared" / unit_slug),
                        "unit_config": str(root / "generated_configs" / f"{unit_slug}.yaml"),
                    }
                )
    return units


def grid_run_rows(config: dict[str, Any], spikes: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    root = grid_output_root(config)
    rows: list[dict[str, Any]] = []
    for unit in grid_unit_rows(config, spikes):
        for method in config["grid"]["methods"]:
            rows.append(
                {
                    **unit,
                    "spike_accession": unit["accession"],
                    "method": str(method),
                    "run_root": str(root / "runs" / unit["unit_slug"] / str(method)),
                }
            )
    return rows


def grid_unit_slug(ani_bin: str, accession: str, prevalence: float, seed: int) -> str:
    return f"ani_{_slug(ani_bin)}__{_slug(accession)}__prev_{_prevalence_slug(prevalence)}__seed{int(seed)}"


def write_selected_spikes(config: dict[str, Any], *, force: bool = False) -> dict[str, str]:
    root = ensure_dir(grid_output_root(config))
    path = root / "selected_spike_genomes.csv"
    _ensure_writable(path, force)
    rows = selected_spike_rows(config)
    _write_csv(path, rows, SPIKE_SELECTION_FIELDS)
    return {"selected_spikes": str(path)}


def grid_status_rows(config: dict[str, Any], spikes: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    spikes = spikes or selected_spike_rows(config)
    base_config = load_grid_base_config(config)
    unit_configs: dict[str, dict[str, Any]] = {}
    prepared_statuses: dict[str, tuple[str, list[str]]] = {}
    rows: list[dict[str, Any]] = []
    for run in grid_run_rows(config, spikes):
        unit_slug = str(run["unit_slug"])
        unit_config = unit_configs.get(unit_slug)
        if unit_config is None:
            unit_config = _unit_simreaduntil_config(base_config, run, config.get("storage", {}))
            unit_configs[unit_slug] = unit_config
            prepared_statuses[unit_slug] = prepared_stage_status(unit_config)
        prepared_status, prepared_details = prepared_statuses[unit_slug]
        run_config = apply_simreaduntil_cli_overrides(
            unit_config,
            classifier_mode=str(run["method"]),
            output_root=str(run["run_root"]),
            prepared_root=str(run["prepared_root"]),
        )
        current_run_status, run_details = run_stage_status(run_config)
        if prepared_status == "partial" or current_run_status == "partial":
            action = "repair_required"
        elif current_run_status == "complete" and prepared_status == "complete":
            action = "reusable"
        elif current_run_status == "complete":
            action = "repair_required"
            prepared_details = [*prepared_details, "completed run is missing its required prepared inputs"]
        elif prepared_status == "complete":
            action = "run"
        else:
            action = "prepare_and_run"
        rows.append(
            {
                **run,
                "prepared_status": prepared_status,
                "run_status": current_run_status,
                "action": action,
                "details": "; ".join([*prepared_details, *run_details]),
            }
        )
    return rows


def write_grid_status(config: dict[str, Any]) -> dict[str, str]:
    root = ensure_dir(grid_output_root(config))
    rows = grid_status_rows(config)
    status_path = root / "grid_status.csv"
    excluded_path = root / "excluded_runs.csv"
    summary_path = root / "grid_status_summary.csv"
    desired_roots = {str(Path(row["run_root"])) for row in rows}
    runs_root = root / "runs"
    excluded_rows = [
        {"run_root": str(path), "reason": "not in active grid"}
        for path in sorted(runs_root.glob("*/*"))
        if path.is_dir() and str(path) not in desired_roots
    ]
    counts = _grid_status_counts(rows, excluded_count=len(excluded_rows))
    _write_csv(status_path, rows, GRID_STATUS_FIELDS)
    _write_csv(excluded_path, excluded_rows, EXCLUDED_RUN_FIELDS)
    _write_csv(summary_path, [{"metric": metric, "count": count} for metric, count in sorted(counts.items())], STATUS_SUMMARY_FIELDS)
    return {
        "grid_status": str(status_path),
        "status_summary": str(summary_path),
        "excluded_runs_csv": str(excluded_path),
        **{metric: str(count) for metric, count in sorted(counts.items())},
    }


def _grid_status_counts(rows: list[dict[str, Any]], *, excluded_count: int = 0) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    counts["desired_runs"] = len(rows)
    counts["excluded_runs"] = excluded_count
    counts["desired_prepared_units"] = len({str(row["prepared_root"]) for row in rows})
    for row in rows:
        counts[f"run_{row['run_status']}"] += 1
        counts[f"action_{row['action']}"] += 1
    counts["prepared_complete_units"] = len({str(row["prepared_root"]) for row in rows if row["prepared_status"] == "complete"})
    counts["prepared_missing_units"] = len({str(row["prepared_root"]) for row in rows if row["prepared_status"] == "missing"})
    counts["prepared_partial_units"] = len({str(row["prepared_root"]) for row in rows if row["prepared_status"] == "partial"})
    return dict(counts)


def write_grid_commands(config: dict[str, Any], *, force: bool = False) -> dict[str, str]:
    root = ensure_dir(grid_output_root(config))
    command_file = Path(config["outputs"].get("command_file") or root / "run_grid.sh")
    spike_path = root / "selected_spike_genomes.csv"
    run_table = root / "grid_runs.csv"
    pending_table = root / "pending_grid_runs.csv"
    config_dir = ensure_dir(root / "generated_configs")
    for path in [command_file, spike_path, run_table, pending_table]:
        _ensure_writable(path, force)

    spikes = selected_spike_rows(config)
    _write_csv(spike_path, spikes, SPIKE_SELECTION_FIELDS)
    base_config = load_grid_base_config(config)
    units = grid_unit_rows(config, spikes)
    run_rows = grid_run_rows(config, spikes)
    status_rows = grid_status_rows(config, spikes)
    partial = [row for row in status_rows if row["action"] == "repair_required"]
    if partial:
        examples = "; ".join(f"{row['run_root']}: {row['details']}" for row in partial[:3])
        raise RuntimeError(f"Found {len(partial)} partial or mismatched active-grid runs. Repair them before generating commands. Examples: {examples}")
    pending_rows = [row for row in status_rows if row["run_status"] == "missing"]
    for unit in units:
        unit_config = _unit_simreaduntil_config(base_config, unit, config.get("storage", {}))
        config_path = Path(unit["unit_config"])
        ensure_dir(config_path.parent)
        _write_yaml(config_path, unit_config)
    _write_csv(run_table, run_rows, GRID_COMMAND_FIELDS)
    _write_csv(pending_table, pending_rows, GRID_COMMAND_FIELDS)
    command_file.write_text("\n".join(_grid_command_lines(units, pending_rows)).rstrip() + "\n", encoding="utf-8")
    return {
        "command_file": str(command_file),
        "grid_runs": str(run_table),
        "pending_grid_runs": str(pending_table),
        "selected_spikes": str(spike_path),
        "generated_configs": str(config_dir),
        "desired_runs": str(len(run_rows)),
        "pending_runs": str(len(pending_rows)),
        "reusable_runs": str(len(run_rows) - len(pending_rows)),
    }


def _grid_command_lines(units: list[dict[str, Any]], pending_rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        "# Generated by scripts/69_run_simreaduntil_aef_grid.py write-commands",
        "# Grid units use a virtual mixed read pool and retain summaries/action logs only.",
        "# Complete stages are skipped; partial stages fail and require explicit repair.",
        "",
    ]
    status_by_unit: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pending_rows:
        status_by_unit[str(row["unit_slug"])].append(row)
    for unit in units:
        unit_pending = status_by_unit.get(str(unit["unit_slug"]), [])
        if not unit_pending:
            continue
        if unit_pending[0]["prepared_status"] == "missing":
            lines.append(f"python scripts/68_run_simreaduntil_virocatch_spikein.py prepare --config {unit['unit_config']} --skip-complete")
        for row in unit_pending:
            lines.append(
                "python scripts/68_run_simreaduntil_virocatch_spikein.py run "
                f"--config {unit['unit_config']} "
                f"--classifier-mode {row['method']} "
                f"--prepared-root {unit['prepared_root']} "
                f"--output-root {row['run_root']} "
                "--skip-complete"
            )
        lines.append("")
    return lines


def _unit_simreaduntil_config(base_config: dict[str, Any], unit: dict[str, Any], storage_config: dict[str, Any] | None = None) -> dict[str, Any]:
    out = json.loads(json.dumps(base_config))
    out.setdefault("project", {})["seed"] = int(unit["seed"])
    out["project"]["name"] = f"{out['project'].get('name', 'simreaduntil')}_aef_{unit['unit_slug']}"
    out.setdefault("spike_in", {})["accession"] = unit["accession"]
    out["spike_in"]["ani_bin"] = unit["ani_bin"]
    out["spike_in"]["role_priority"] = ["test"]
    out["spike_in"]["target_fraction_bases"] = float(unit["prevalence"])
    out.setdefault("simreaduntil", {})["read_pool_shuffle_seed"] = int(unit["seed"])
    if storage_config:
        out.setdefault("storage", {}).update(json.loads(json.dumps(storage_config)))
    if out.get("storage", {}).get("virtual_mixed_read_pool", False):
        out["simreaduntil"]["shuffle_reads"] = False
    out.setdefault("outputs", {})["root"] = unit["prepared_root"]
    out["inputs"] = json.loads(json.dumps(base_config.get("inputs", {})))
    out["inputs"].pop("prepared_root", None)
    return out


def summarize_grid_outputs(config: dict[str, Any], *, allow_missing: bool = False) -> dict[str, str]:
    root = ensure_dir(grid_output_root(config))
    run_rows = grid_run_rows(config)
    final_time = int(config["analysis"].get("final_time_seconds", 3600))
    time_bin = int(config["analysis"].get("time_bin_seconds", 60))
    fast_summary = _augment_existing_grid_summaries_if_current(config, run_rows, root, time_bin, final_time)
    if fast_summary is not None:
        return fast_summary
    if allow_missing:
        missing_path = root / "missing_runs.csv"
        _write_csv(missing_path, [{"missing": "existing aef_replicate_summary.csv/aef_over_time_summary.csv required"}], ["missing"])
        return {"missing_runs": str(missing_path)}
    raise RuntimeError("Existing AEF replicate/time summaries are required for this summarize pass.")


def _augment_existing_grid_summaries_if_current(
    config: dict[str, Any],
    run_rows: list[dict[str, Any]],
    root: Path,
    time_bin: int,
    final_time: int,
) -> dict[str, str] | None:
    replicate_path = root / "aef_replicate_summary.csv"
    time_path = root / "aef_over_time_summary.csv"
    if not replicate_path.exists() or not time_path.exists():
        return None
    replicate_rows = _active_prevalence_rows(_read_csv(replicate_path), config)
    desired_keys = {_summary_key(row) for row in run_rows}
    observed_keys = {_summary_key(row) for row in replicate_rows}
    if desired_keys != observed_keys:
        return None
    time_rows = _active_prevalence_rows(_read_csv(time_path), config)
    time_by_key: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in time_rows:
        time_by_key[_summary_key(row)].append(row)
    updated_replicates = []
    for row in replicate_rows:
        out = dict(row)
        key = _summary_key(row)
        out["log2_common_control_aef_auc_1h"] = _fmt_float(_time_normalized_auc(time_by_key.get(key, []), "log2_common_control_aef", final_time, neutral_value=0.0))
        out["common_control_aef_auc_1h"] = _fmt_float(_time_normalized_auc(time_by_key.get(key, []), "common_control_aef", final_time, neutral_value=1.0))
        updated_replicates.append(out)
    pore_rows = _primary_pore_summary_rows(config, run_rows, time_bin, final_time)
    pore_path = root / "pore_state_over_time_summary.csv"
    agg_path = root / "aef_by_ani_bin_prevalence_method.csv"
    boot_path = root / "aef_pairwise_bootstrap_by_ani_bin.csv"
    diag_path = root / "classifier_diagnostics_by_ani_bin.csv"
    missing_path = root / "missing_runs.csv"
    _write_csv(missing_path, [], ["missing"])
    _write_csv(replicate_path, updated_replicates, AEF_REPLICATE_FIELDS)
    _write_csv(time_path, time_rows, AEF_TIME_FIELDS)
    _write_csv(pore_path, pore_rows, PORE_TIME_FIELDS)
    aggregate_rows = aggregate_aef_rows(updated_replicates)
    _write_csv(agg_path, aggregate_rows, AEF_AGG_FIELDS)
    _write_csv(boot_path, pairwise_bootstrap_rows(updated_replicates, config), BOOTSTRAP_FIELDS)
    _write_csv(diag_path, classifier_diagnostic_rows(updated_replicates), AEF_AGG_FIELDS)
    return {
        "replicate_summary": str(replicate_path),
        "time_summary": str(time_path),
        "pore_state_summary": str(pore_path),
        "aggregate_summary": str(agg_path),
        "pairwise_bootstrap": str(boot_path),
        "classifier_diagnostics": str(diag_path),
        "missing_runs": str(missing_path),
        "summary_mode": "augmented_existing",
    }


def _primary_pore_summary_rows(config: dict[str, Any], run_rows: list[dict[str, Any]], time_bin: int, final_time: int) -> list[dict[str, Any]]:
    primary = str(float(config["grid"].get("primary_prevalence", 0.0001)))
    out: list[dict[str, Any]] = []
    for row in run_rows:
        if str(float(row["prevalence"])) != primary:
            continue
        run_root = Path(row["run_root"])
        paths = {
            "action_log": run_root / "classifier_action_log.tsv",
            "legacy_action_log": run_root / "virocatch_action_log.tsv",
        }
        status_path = run_root / "channel_status.tsv"
        if not status_path.exists():
            raise FileNotFoundError(status_path)
        pore_states = _pore_state_rows_from_channel_status(_read_tsv_path(status_path), paths, time_bin, final_time)
        out.extend(_grid_pore_rows({**row, "pore_states": pore_states}))
    return out


def _summary_key(row: dict[str, Any]) -> tuple[str, str, str, str, str]:
    return (
        str(row["ani_bin"]),
        str(row.get("spike_accession") or row.get("accession")),
        str(float(row["prevalence"])),
        str(int(float(row["seed"]))),
        str(row["method"]),
    )


def _common_control_by_time(method_runs: dict[str, dict[str, Any]], pseudocount: int) -> dict[int, dict[str, Any]]:
    time_bins = sorted({time_bin for run in method_runs.values() for time_bin in run["condition_stats"]})
    out: dict[int, dict[str, Any]] = {}
    for time_bin in time_bins:
        total = 0
        spike = 0
        for run in method_runs.values():
            control = run["condition_stats"].get(time_bin, {}).get("control", {})
            total += int(control.get("total_bases", 0))
            spike += int(control.get("spike_bases", 0))
        used_pseudocount = int(spike == 0 and total > 0)
        adjusted_spike = spike if spike > 0 else (pseudocount if total > 0 else 0)
        out[time_bin] = {
            "total_bases": total,
            "spike_bases": spike,
            "adjusted_spike_bases": adjusted_spike,
            "used_pseudocount": used_pseudocount,
            "spike_fraction": _fraction(adjusted_spike, total),
        }
    return out


def _common_control_method_time_rows(run: dict[str, Any], common_by_time: dict[int, dict[str, Any]], final_time: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for time_bin in sorted(common_by_time):
        if time_bin > final_time:
            continue
        common = common_by_time[time_bin]
        ads = run["condition_stats"].get(time_bin, {}).get(run["ads_condition"], {})
        ads_total = int(ads.get("total_bases", 0))
        ads_spike = int(ads.get("spike_bases", 0))
        ads_fraction = _fraction(ads_spike, ads_total)
        control_fraction = float(common["spike_fraction"])
        aef = ads_fraction / control_fraction if control_fraction > 0 else math.nan
        log2_aef = math.log2(aef) if aef > 0 else math.nan
        out.append(
            {
                "ani_bin": run["ani_bin"],
                "spike_accession": run["accession"],
                "prevalence": run["prevalence"],
                "seed": run["seed"],
                "method": run["method"],
                "time_bin": time_bin,
                "common_control_total_bases": common["total_bases"],
                "common_control_spike_bases": common["spike_bases"],
                "common_control_used_pseudocount": common["used_pseudocount"],
                "common_control_spike_fraction": _fmt_float(control_fraction),
                "ads_total_bases": ads_total,
                "ads_spike_bases": ads_spike,
                "ads_spike_fraction": _fmt_float(ads_fraction),
                "common_control_aef": _fmt_float(aef),
                "log2_common_control_aef": _fmt_float(log2_aef),
            }
        )
    return out


def _time_normalized_auc(rows: list[dict[str, Any]], field: str, final_time: int, *, neutral_value: float) -> float:
    points: list[tuple[float, float]] = []
    for row in rows:
        value = _float_value(row.get(field))
        if not math.isfinite(value):
            continue
        try:
            time = float(row["time_bin"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0.0 <= time <= float(final_time):
            points.append((time, value))
    if not points:
        return math.nan
    points.sort(key=lambda item: item[0])
    series: list[tuple[float, float]] = [(0.0, float(neutral_value))]
    series.extend((time, value) for time, value in points if time > 0)
    if series[-1][0] < final_time:
        series.append((float(final_time), series[-1][1]))
    area = 0.0
    for (left_time, left_value), (right_time, right_value) in zip(series, series[1:]):
        area += (right_time - left_time) * (left_value + right_value) / 2.0
    return area / float(final_time) if final_time > 0 else math.nan


def aggregate_aef_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["ani_bin"]), str(row["prevalence"]), str(row["method"]))].append(row)
    out = []
    for (ani_bin, prevalence, method), items in sorted(grouped.items(), key=lambda item: (_ani_sort_key(item[0][0]), float(item[0][1]), item[0][2])):
        log2_values = _finite_values(item.get("log2_common_control_aef") for item in items)
        aef_values = _finite_values(item.get("common_control_aef") for item in items)
        log2_auc_values = _finite_values(item.get("log2_common_control_aef_auc_1h") for item in items)
        aef_auc_values = _finite_values(item.get("common_control_aef_auc_1h") for item in items)
        coverage_values = _finite_values(item.get("final_spike_coverage") for item in items)
        precision_values = _finite_values(item.get("precision") for item in items)
        f1_values = _finite_values(item.get("f1") for item in items)
        fp_values = _finite_values(item.get("fp") for item in items)
        out.append(
            {
                "ani_bin": ani_bin,
                "prevalence": prevalence,
                "method": method,
                "n": len(items),
                "mean_log2_common_control_aef": _fmt_float(_mean(log2_values)),
                "median_log2_common_control_aef": _fmt_float(_median_or_nan(log2_values)),
                "q25_log2_common_control_aef": _fmt_float(_quantile(log2_values, 0.25)),
                "q75_log2_common_control_aef": _fmt_float(_quantile(log2_values, 0.75)),
                "median_common_control_aef": _fmt_float(_median_or_nan(aef_values)),
                "mean_log2_common_control_aef_auc_1h": _fmt_float(_mean(log2_auc_values)),
                "median_log2_common_control_aef_auc_1h": _fmt_float(_median_or_nan(log2_auc_values)),
                "mean_common_control_aef_auc_1h": _fmt_float(_mean(aef_auc_values)),
                "median_common_control_aef_auc_1h": _fmt_float(_median_or_nan(aef_auc_values)),
                "median_final_spike_coverage": _fmt_float(_median_or_nan(coverage_values)),
                "median_precision": _fmt_float(_median_or_nan(precision_values)),
                "median_f1": _fmt_float(_median_or_nan(f1_values)),
                "median_fp": _fmt_float(_median_or_nan(fp_values)),
            }
        )
    return out


def classifier_diagnostic_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return aggregate_aef_rows(rows)


def pairwise_bootstrap_rows(rows: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    iterations = int(config["analysis"].get("bootstrap_iterations", 1000))
    rng = np.random.default_rng(int(config["analysis"].get("bootstrap_seed", 42)))
    grouped: dict[tuple[str, str], dict[tuple[str, str, str], dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        unit = (str(row["spike_accession"]), str(row["prevalence"]), str(row["seed"]))
        grouped[(str(row["ani_bin"]), str(row["prevalence"]))][unit][str(row["method"])] = _float_value(row.get("log2_common_control_aef"))
    methods = [str(method) for method in config["grid"]["methods"]]
    out = []
    for (ani_bin, prevalence), unit_map in sorted(grouped.items(), key=lambda item: (_ani_sort_key(item[0][0]), float(item[0][1]))):
        for i, method_a in enumerate(methods):
            for method_b in methods[i + 1 :]:
                deltas = [
                    values[method_a] - values[method_b]
                    for values in unit_map.values()
                    if method_a in values and method_b in values and math.isfinite(values[method_a]) and math.isfinite(values[method_b])
                ]
                if not deltas:
                    continue
                arr = np.asarray(deltas, dtype=float)
                samples = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _idx in range(iterations)]
                out.append(
                    {
                        "ani_bin": ani_bin,
                        "prevalence": prevalence,
                        "method_a": method_a,
                        "method_b": method_b,
                        "paired_n": len(deltas),
                        "mean_delta_log2_aef": _fmt_float(float(np.mean(arr))),
                        "median_delta_log2_aef": _fmt_float(float(np.median(arr))),
                        "ci95_low": _fmt_float(float(np.quantile(samples, 0.025))),
                        "ci95_high": _fmt_float(float(np.quantile(samples, 0.975))),
                        "prob_delta_gt_0": _fmt_float(float(np.mean(np.asarray(samples) > 0))),
                    }
                )
    return out


def overall_enrichment_summary_rows(
    time_rows: list[dict[str, str]],
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    unit_rows = _overall_unit_auc_rows(time_rows, config)
    return _overall_auc_summary_rows(unit_rows), _overall_win_rate_rows(unit_rows, config), unit_rows


def _overall_unit_auc_rows(time_rows: list[dict[str, str]], config: dict[str, Any]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in time_rows:
        grouped[_summary_key(row)].append(row)
    out: list[dict[str, Any]] = []
    for key, rows in grouped.items():
        ani_bin, spike_accession, prevalence, seed, method = key
        for label, seconds in _auc_window_specs(config):
            out.append(
                {
                    "ani_bin": ani_bin,
                    "spike_accession": spike_accession,
                    "prevalence": prevalence,
                    "spike_in_percent": _spike_in_percent_text(prevalence),
                    "seed": seed,
                    "method": method,
                    "window": label,
                    "window_seconds": seconds,
                    "log2_common_control_aef_auc": _time_normalized_auc(
                        rows,
                        "log2_common_control_aef",
                        seconds,
                        neutral_value=0.0,
                    ),
                    "common_control_aef_auc": _time_normalized_auc(
                        rows,
                        "common_control_aef",
                        seconds,
                        neutral_value=1.0,
                    ),
                }
            )
    return out


def _auc_window_specs(config: dict[str, Any]) -> list[tuple[str, int]]:
    final_time = int(config.get("analysis", {}).get("final_time_seconds", 3600))
    windows = [("15m", 900), ("30m", 1800), ("1h", 3600)]
    return [(label, seconds) for label, seconds in windows if seconds <= final_time]


def _overall_auc_summary_rows(unit_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in unit_rows:
        grouped[(str(row["prevalence"]), int(row["window_seconds"]), str(row["method"]))].append(row)
    out: list[dict[str, Any]] = []
    for (prevalence, window_seconds, method), rows in sorted(grouped.items(), key=lambda item: (float(item[0][0]), item[0][1], _method_sort_key(item[0][2]))):
        log2_values = _finite_values(row.get("log2_common_control_aef_auc") for row in rows)
        aef_values = _finite_values(row.get("common_control_aef_auc") for row in rows)
        out.append(
            {
                "prevalence": prevalence,
                "spike_in_percent": _spike_in_percent_text(prevalence),
                "window": _window_label(window_seconds),
                "window_seconds": window_seconds,
                "method": method,
                "n": len(log2_values),
                "median_log2_common_control_aef_auc": _fmt_float(_median_or_nan(log2_values)),
                "mean_log2_common_control_aef_auc": _fmt_float(_mean(log2_values)),
                "q25_log2_common_control_aef_auc": _fmt_float(_quantile(log2_values, 0.25)),
                "q75_log2_common_control_aef_auc": _fmt_float(_quantile(log2_values, 0.75)),
                "median_common_control_aef_auc": _fmt_float(_median_or_nan(aef_values)),
            }
        )
    return out


def _overall_win_rate_rows(unit_rows: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    return _paired_win_rate_rows(unit_rows, config, value_field="log2_common_control_aef_auc")


def _paired_win_rate_rows(
    unit_rows: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    value_field: str,
) -> list[dict[str, Any]]:
    methods = [str(method) for method in config["grid"]["methods"]]
    grouped: dict[tuple[str, int, str, str, str], dict[str, float]] = defaultdict(dict)
    for row in unit_rows:
        key = (
            str(row["prevalence"]),
            int(row["window_seconds"]),
            str(row["ani_bin"]),
            str(row["spike_accession"]),
            str(row["seed"]),
        )
        value = _float_value(row.get(value_field))
        if math.isfinite(value):
            grouped[key][str(row["method"])] = value
    wins: dict[tuple[str, int, str], float] = defaultdict(float)
    paired_units: dict[tuple[str, int], int] = defaultdict(int)
    for (prevalence, window_seconds, _ani_bin, _spike_accession, _seed), values in grouped.items():
        if not all(method in values for method in methods):
            continue
        paired_units[(prevalence, window_seconds)] += 1
        best = max(values[method] for method in methods)
        winners = [method for method in methods if abs(values[method] - best) < 1e-12]
        for method in winners:
            wins[(prevalence, window_seconds, method)] += 1.0 / len(winners)
    out: list[dict[str, Any]] = []
    for prevalence, window_seconds in sorted(paired_units, key=lambda item: (float(item[0]), item[1])):
        total = paired_units[(prevalence, window_seconds)]
        for method in methods:
            method_wins = wins[(prevalence, window_seconds, method)]
            out.append(
                {
                    "prevalence": prevalence,
                    "spike_in_percent": _spike_in_percent_text(prevalence),
                    "window": _window_label(window_seconds),
                    "window_seconds": window_seconds,
                    "method": method,
                    "paired_units": total,
                    "wins": _fmt_float(method_wins),
                    "win_rate": _fmt_float(_fraction(method_wins, total)),
                }
            )
    return out


def _paired_win_rate_rows_from_genome_auc(
    genome_rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    methods = [str(method) for method in config["grid"]["methods"]]
    grouped: dict[tuple[str, str, str, str], dict[str, float]] = defaultdict(dict)
    for row in genome_rows:
        key = (
            str(row["prevalence"]),
            str(row["window"]),
            str(row["ani_bin"]),
            str(row["spike_accession"]),
        )
        value = _float_value(row.get("common_control_aef_auc"))
        if math.isfinite(value):
            grouped[key][str(row["method"])] = value
    wins: dict[tuple[str, str, str], float] = defaultdict(float)
    paired_units: dict[tuple[str, str], int] = defaultdict(int)
    for (prevalence, window, _ani_bin, _spike_accession), values in grouped.items():
        if not all(method in values for method in methods):
            continue
        paired_units[(prevalence, window)] += 1
        best = max(values[method] for method in methods)
        winners = [method for method in methods if abs(values[method] - best) < 1e-12]
        for method in winners:
            wins[(prevalence, window, method)] += 1.0 / len(winners)
    out: list[dict[str, Any]] = []
    for prevalence, window in sorted(paired_units, key=lambda item: (float(item[0]), _window_sort_key(item[1]))):
        total = paired_units[(prevalence, window)]
        for method in methods:
            method_wins = wins[(prevalence, window, method)]
            out.append(
                {
                    "prevalence": prevalence,
                    "spike_in_percent": _spike_in_percent_text(prevalence),
                    "window": window,
                    "window_seconds": _window_seconds(window),
                    "method": method,
                    "paired_units": total,
                    "wins": _fmt_float(method_wins),
                    "win_rate": _fmt_float(_fraction(method_wins, total)),
                }
            )
    return out


def _selected_genome_level_auc_rows(
    unit_auc_rows: list[dict[str, Any]],
    prevalence: str,
    *,
    windows: tuple[str, ...] = ("30m", "1h"),
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for row in unit_auc_rows:
        if str(float(row["prevalence"])) != str(float(prevalence)):
            continue
        if str(row["window"]) not in windows:
            continue
        value = _float_value(row.get("common_control_aef_auc"))
        if math.isfinite(value):
            grouped[(str(row["window"]), str(row["ani_bin"]), str(row["spike_accession"]), str(row["method"]))].append(value)
    out = []
    for (window, ani_bin, accession, method), values in sorted(grouped.items(), key=lambda item: (_window_sort_key(item[0][0]), item[0][1], item[0][2], _method_sort_key(item[0][3]))):
        out.append(
            {
                "prevalence": str(float(prevalence)),
                "spike_in_percent": _spike_in_percent_text(prevalence),
                "window": window,
                "window_seconds": _window_seconds(window),
                "ani_bin": ani_bin,
                "spike_accession": accession,
                "method": method,
                "seed_replicates": len(values),
                "common_control_aef_auc": _mean(values),
            }
        )
    return out


def _selected_absolute_auc_pairwise_stats(
    unit_auc_rows: list[dict[str, Any]],
    config: dict[str, Any],
    prevalence: str,
) -> list[dict[str, Any]]:
    genome_rows = _selected_genome_level_auc_rows(unit_auc_rows, prevalence)
    methods = [str(method) for method in config["grid"]["methods"]]
    comparators = [method for method in methods if method != "virocatch"]
    values: dict[tuple[str, str, str, str], float] = {}
    for row in genome_rows:
        values[(str(row["window"]), str(row["ani_bin"]), str(row["spike_accession"]), str(row["method"]))] = _float_value(row.get("common_control_aef_auc"))
    iterations = int(config.get("analysis", {}).get("bootstrap_iterations", 1000))
    seed = int(config.get("analysis", {}).get("bootstrap_seed", 42))
    out: list[dict[str, Any]] = []
    for window in ("30m", "1h"):
        units = sorted({(ani_bin, accession) for item_window, ani_bin, accession, _method in values if item_window == window})
        for offset, comparator in enumerate(comparators):
            deltas = []
            wins_a = wins_b = ties = 0
            for ani_bin, accession in units:
                a = values.get((window, ani_bin, accession, "virocatch"))
                b = values.get((window, ani_bin, accession, comparator))
                if a is None or b is None or not math.isfinite(a) or not math.isfinite(b):
                    continue
                delta = a - b
                deltas.append(delta)
                if abs(delta) < 1e-12:
                    ties += 1
                elif delta > 0:
                    wins_a += 1
                else:
                    wins_b += 1
            median_delta = _median_or_nan(deltas)
            ci_low, ci_high = _bootstrap_median_ci(deltas, iterations=iterations, seed=seed + _window_seconds(window) + offset)
            p_value = _exact_one_sided_sign_test_p_value(wins_a, wins_b)
            out.append(
                {
                    "prevalence": str(float(prevalence)),
                    "spike_in_percent": _spike_in_percent_text(prevalence),
                    "window": window,
                    "window_seconds": _window_seconds(window),
                    "method_a": "virocatch",
                    "method_b": comparator,
                    "n_genomes": len(deltas),
                    "wins_a": wins_a,
                    "wins_b": wins_b,
                    "ties": ties,
                    "median_delta_a_minus_b": _fmt_float(median_delta),
                    "mean_delta_a_minus_b": _fmt_float(_mean(deltas)),
                    "bootstrap_ci95_low_median_delta": _fmt_float(ci_low),
                    "bootstrap_ci95_high_median_delta": _fmt_float(ci_high),
                    "p_one_sided_sign_test_a_gt_b": _fmt_float(p_value),
                    "significance": _p_value_stars(p_value),
                }
            )
    return out


def _exact_one_sided_sign_test_p_value(wins: int, losses: int) -> float:
    n = wins + losses
    if n <= 0:
        return 1.0
    tail = sum(math.comb(n, count) for count in range(wins, n + 1))
    return float(tail / (2**n))


def _bootstrap_median_ci(values: list[float], *, iterations: int, seed: int) -> tuple[float, float]:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return math.nan, math.nan
    if len(finite) == 1 or iterations <= 0:
        value = _median_or_nan(finite)
        return value, value
    rng = np.random.default_rng(seed)
    arr = np.asarray(finite, dtype=float)
    samples = np.empty(iterations, dtype=float)
    for idx in range(iterations):
        samples[idx] = float(np.median(rng.choice(arr, size=len(arr), replace=True)))
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def _p_value_stars(p_value: float) -> str:
    if not math.isfinite(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def plot_grid_outputs(config: dict[str, Any], *, selected_prevalence: float | None = None) -> dict[str, str]:
    root = grid_output_root(config)
    fig_dir = ensure_dir(root / "figures")
    replicate_rows = _active_prevalence_rows(_read_csv(root / "aef_replicate_summary.csv"), config)
    time_rows = _active_prevalence_rows(_read_csv(root / "aef_over_time_summary.csv"), config)
    aggregate_rows = _active_prevalence_rows(_read_csv(root / "aef_by_ani_bin_prevalence_method.csv"), config)
    pore_path = root / "pore_state_over_time_summary.csv"
    pore_rows = _active_prevalence_rows(_read_csv(pore_path), config) if pore_path.exists() else []
    auc_summary_rows, win_rate_rows, unit_auc_rows = overall_enrichment_summary_rows(time_rows, config)
    auc_summary_path = root / "overall_enrichment_auc_summary.csv"
    win_rate_path = root / "overall_enrichment_win_rate.csv"
    _write_csv(auc_summary_path, auc_summary_rows, OVERALL_AUC_SUMMARY_FIELDS)
    _write_csv(win_rate_path, win_rate_rows, OVERALL_WIN_RATE_FIELDS)
    plt = _import_matplotlib_pyplot()
    selected = _selected_plot_prevalence(time_rows, config, selected_prevalence)
    selected_output = fig_dir / f"selected_spikein_absolute_enrichment_{_spike_in_plot_slug(selected)}.png"
    selected_pairwise_rows = _selected_absolute_auc_pairwise_stats(unit_auc_rows, config, selected)
    selected_pairwise_path = root / f"selected_spikein_absolute_aef_auc_pairwise_stats_{_spike_in_plot_slug(selected)}.csv"
    _write_csv(selected_pairwise_path, selected_pairwise_rows, SELECTED_AUC_PAIRWISE_STATS_FIELDS)
    outputs = {
        "overall_enrichment_auc_summary": str(auc_summary_path),
        "overall_enrichment_win_rate": str(win_rate_path),
        "overall_fast_enrichment_summary": str(
            _plot_overall_fast_enrichment_summary(
                auc_summary_rows,
                win_rate_rows,
                time_rows,
                config,
                fig_dir / "overall_fast_enrichment_summary.png",
                plt,
            )
        ),
        "overall_fp_precision_secondary": str(
            _plot_overall_fp_precision_secondary(
                replicate_rows,
                unit_auc_rows,
                fig_dir / "overall_fp_precision_secondary.png",
                plt,
            )
        ),
        "selected_spikein_absolute_enrichment": str(
            _plot_selected_spikein_absolute_enrichment(
                auc_summary_rows,
                unit_auc_rows,
                time_rows,
                config,
                selected,
                selected_output,
                plt,
            )
        ),
        "selected_spikein_absolute_aef_auc_pairwise_stats": str(selected_pairwise_path),
        "selected_spikein_absolute_aef_auc_boxplot": str(
            _plot_selected_absolute_auc_boxplot(
                unit_auc_rows,
                selected_pairwise_rows,
                selected,
                fig_dir / f"selected_spikein_absolute_aef_auc_boxplot_{_spike_in_plot_slug(selected)}.png",
                plt,
            )
        ),
        "virocatch_best_claim_three_plots": str(
            _plot_virocatch_best_claim_three_plots(
                unit_auc_rows,
                selected_pairwise_rows,
                time_rows,
                config,
                selected,
                fig_dir / f"virocatch_best_claim_three_plots_{_spike_in_plot_slug(selected)}.png",
                plt,
            )
        ),
        "virocatch_best_claim_three_plots_no_annotations": str(
            _plot_virocatch_best_claim_three_plots(
                unit_auc_rows,
                selected_pairwise_rows,
                time_rows,
                config,
                selected,
                fig_dir / f"virocatch_best_claim_three_plots_no_annotations_{_spike_in_plot_slug(selected)}.png",
                plt,
                annotate=False,
            )
        ),
        "virocatch_best_claim_three_plots_stats_only": str(
            _plot_virocatch_best_claim_three_plots(
                unit_auc_rows,
                selected_pairwise_rows,
                time_rows,
                config,
                selected,
                fig_dir / f"virocatch_best_claim_three_plots_stats_only_{_spike_in_plot_slug(selected)}.png",
                plt,
                annotate=False,
                annotate_stats=True,
                hide_axis_labels=True,
                hide_panel_titles=True,
                hide_figure_title=True,
                x_tick_label_size=CLAIM_FIGURE_STATS_ONLY_X_TICK_LABEL_SIZE,
                y_tick_label_size=CLAIM_FIGURE_STATS_ONLY_Y_TICK_LABEL_SIZE,
                legend_font_size=CLAIM_FIGURE_STATS_ONLY_LEGEND_FONT_SIZE,
                spine_width=CLAIM_FIGURE_STATS_ONLY_SPINE_WIDTH,
            )
        ),
        "final_aef_by_ani_prevalence": str(_plot_final_aef_by_ani(aggregate_rows, fig_dir / "final_log2_aef_by_ani_prevalence.png", plt)),
        "final_aef_by_ani_prevalence_with_all_ani_mean": str(
            _plot_final_aef_by_ani_with_all_ani_stat(aggregate_rows, replicate_rows, fig_dir / "final_log2_aef_by_ani_prevalence_with_all_ani_mean.png", plt, stat="mean")
        ),
        "final_aef_by_ani_prevalence_with_all_ani_median": str(
            _plot_final_aef_by_ani_with_all_ani_stat(aggregate_rows, replicate_rows, fig_dir / "final_log2_aef_by_ani_prevalence_with_all_ani_median.png", plt, stat="median")
        ),
        "final_absolute_aef_by_ani_prevalence_with_all_ani_mean": str(
            _plot_final_absolute_aef_by_ani_with_all_ani_stat(
                aggregate_rows,
                replicate_rows,
                fig_dir / "final_absolute_aef_by_ani_prevalence_with_all_ani_mean.png",
                plt,
                stat="mean",
            )
        ),
        "final_absolute_aef_by_ani_prevalence_with_all_ani_median": str(
            _plot_final_absolute_aef_by_ani_with_all_ani_stat(
                aggregate_rows,
                replicate_rows,
                fig_dir / "final_absolute_aef_by_ani_prevalence_with_all_ani_median.png",
                plt,
                stat="median",
            )
        ),
        "aef_over_time_primary_prevalence": str(_plot_aef_over_time(time_rows, config, fig_dir / "aef_over_time_primary_prevalence.png", plt)),
        "aef_auc_by_ani_spikein_method": str(_plot_aef_auc_by_ani_spikein_method(aggregate_rows, fig_dir / "aef_auc_by_ani_spikein_method.png", plt)),
        "pores_over_time_primary_spikein": str(_plot_pores_over_time_primary_spikein(pore_rows, config, fig_dir / "pores_over_time_primary_spikein.png", plt)) if pore_rows else "",
        "spike_coverage_by_ani": str(_plot_spike_coverage(aggregate_rows, config, fig_dir / "spike_coverage_by_ani.png", plt)),
        "spike_coverage_by_ani_with_all_ani_mean": str(
            _plot_spike_coverage_with_all_ani_stat(aggregate_rows, replicate_rows, config, fig_dir / "spike_coverage_by_ani_with_all_ani_mean.png", plt, stat="mean")
        ),
        "spike_coverage_by_ani_with_all_ani_median": str(
            _plot_spike_coverage_with_all_ani_stat(aggregate_rows, replicate_rows, config, fig_dir / "spike_coverage_by_ani_with_all_ani_median.png", plt, stat="median")
        ),
        "precision_f1_vs_aef": str(_plot_precision_f1_vs_aef(replicate_rows, fig_dir / "precision_f1_vs_aef.png", plt)),
        "fp_burden_by_method_ani": str(_plot_fp_burden(aggregate_rows, config, fig_dir / "fp_burden_by_method_ani.png", plt)),
        "fp_burden_by_method_ani_with_all_ani_mean": str(
            _plot_fp_burden_with_all_ani_stat(aggregate_rows, replicate_rows, config, fig_dir / "fp_burden_by_method_ani_with_all_ani_mean.png", plt, stat="mean")
        ),
        "fp_burden_by_method_ani_with_all_ani_median": str(
            _plot_fp_burden_with_all_ani_stat(aggregate_rows, replicate_rows, config, fig_dir / "fp_burden_by_method_ani_with_all_ani_median.png", plt, stat="median")
        ),
    }
    return outputs


def _plot_final_aef_by_ani(rows: list[dict[str, str]], output: Path, plt: Any) -> Path:
    prevalences = sorted({row["prevalence"] for row in rows}, key=float)
    methods = _ordered_methods(rows)
    ani_bins = _ordered_ani_bins(row["ani_bin"] for row in rows)
    fig, axes = plt.subplots(1, len(prevalences), figsize=(5.0 * len(prevalences), 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, prevalence in zip(axes, prevalences):
        for method in methods:
            values = [_aggregate_value(rows, ani_bin, prevalence, method, "median_log2_common_control_aef") for ani_bin in ani_bins]
            ax.plot(range(len(ani_bins)), values, marker="o", label=_method_label(method))
        ax.set_title(_spike_in_title(prevalence))
        ax.set_xticks(range(len(ani_bins)))
        ax.set_xticklabels(ani_bins, rotation=45, ha="right")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("median final log2 common-control AEF")
    axes[-1].legend(frameon=False)
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_final_aef_by_ani_with_all_ani_stat(rows: list[dict[str, str]], replicate_rows: list[dict[str, str]], output: Path, plt: Any, *, stat: str) -> Path:
    return _plot_line_with_all_ani_bar(
        rows,
        replicate_rows,
        output,
        plt,
        aggregate_field="median_log2_common_control_aef",
        replicate_field="log2_common_control_aef",
        ylabel=f"median per-bin / {stat} all-ANI final log2 AEF",
        stat=stat,
    )


def _plot_final_absolute_aef_by_ani_with_all_ani_stat(rows: list[dict[str, str]], replicate_rows: list[dict[str, str]], output: Path, plt: Any, *, stat: str) -> Path:
    return _plot_line_with_all_ani_bar(
        rows,
        replicate_rows,
        output,
        plt,
        aggregate_field="median_common_control_aef",
        replicate_field="common_control_aef",
        ylabel=f"median per-bin / {stat} all-ANI absolute AEF",
        stat=stat,
        sharey=False,
    )


def _plot_line_with_all_ani_bar(
    rows: list[dict[str, str]],
    replicate_rows: list[dict[str, str]],
    output: Path,
    plt: Any,
    *,
    aggregate_field: str,
    replicate_field: str,
    ylabel: str,
    stat: str,
    sharey: bool = True,
) -> Path:
    prevalences = sorted({row["prevalence"] for row in rows}, key=float)
    methods = _ordered_methods(rows)
    ani_bins = _ordered_ani_bins(row["ani_bin"] for row in rows)
    all_ani_x = len(ani_bins) + 0.35
    width = 0.78 / max(1, len(methods))
    fig, axes = plt.subplots(1, len(prevalences), figsize=(5.4 * len(prevalences), 4.7), sharey=sharey)
    axes = np.atleast_1d(axes)
    for ax, prevalence in zip(axes, prevalences):
        for method_idx, method in enumerate(methods):
            values = [_aggregate_value(rows, ani_bin, prevalence, method, aggregate_field) for ani_bin in ani_bins]
            line = ax.plot(range(len(ani_bins)), values, marker="o", label=_method_label(method))[0]
            overall = _overall_method_stat(replicate_rows, prevalence, method, replicate_field, stat=stat)
            bar_x = all_ani_x + (method_idx - (len(methods) - 1) / 2) * width
            bars = ax.bar(bar_x, overall, width=width, color=line.get_color(), alpha=0.85)
            _annotate_bars(ax, bars, value_format=".2f", rotation=90)
        ax.axvline(len(ani_bins) - 0.35, color="0.55", linestyle="--", linewidth=1.0)
        ax.set_title(_spike_in_title(prevalence))
        ax.set_xticks([*range(len(ani_bins)), all_ani_x])
        ax.set_xticklabels([*ani_bins, f"All ANI\n{stat}"], rotation=45, ha="right")
        ax.grid(True, axis="y", alpha=0.25)
        ax.set_ylabel(ylabel)
        _add_bar_label_headroom(ax)
    axes[-1].legend(frameon=False)
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_aef_over_time(rows: list[dict[str, str]], config: dict[str, Any], output: Path, plt: Any) -> Path:
    primary = str(float(config["grid"].get("primary_prevalence", 0.0001)))
    methods = _ordered_methods(rows)
    by_method_time: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in rows:
        if str(float(row["prevalence"])) != primary:
            continue
        value = _float_value(row.get("log2_common_control_aef"))
        if math.isfinite(value):
            by_method_time[(row["method"], int(float(row["time_bin"])))].append(value)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for method in methods:
        times = sorted({time for item_method, time in by_method_time if item_method == method})
        medians = [_median_or_nan(by_method_time[(method, time)]) for time in times]
        ax.plot(times, medians, marker="o", label=_method_label(method))
    ax.set_xlabel("simulation time (s)")
    ax.set_ylabel("median log2 common-control AEF")
    ax.set_title(f"AEF over time at {_spike_in_title(primary)}")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_aef_auc_by_ani_spikein_method(rows: list[dict[str, str]], output: Path, plt: Any) -> Path:
    prevalences = sorted({row["prevalence"] for row in rows}, key=float)
    methods = _ordered_methods(rows)
    ani_bins = _ordered_ani_bins(row["ani_bin"] for row in rows)
    fig, axes = plt.subplots(2, len(prevalences), figsize=(5.2 * len(prevalences), 8.0), sharex=True)
    axes = np.atleast_2d(axes)
    metrics = [
        ("median_log2_common_control_aef_auc_1h", "time-normalized log2 AEF AUC"),
        ("median_common_control_aef_auc_1h", "time-normalized absolute AEF AUC"),
    ]
    for row_idx, (metric, ylabel) in enumerate(metrics):
        for ax, prevalence in zip(axes[row_idx], prevalences):
            for method in methods:
                values = [_aggregate_value(rows, ani_bin, prevalence, method, metric) for ani_bin in ani_bins]
                ax.plot(range(len(ani_bins)), values, marker="o", label=_method_label(method))
            ax.set_title(_spike_in_title(prevalence))
            ax.set_xticks(range(len(ani_bins)))
            ax.set_xticklabels(ani_bins, rotation=45, ha="right")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.25)
    axes[0][-1].legend(frameon=False)
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_overall_fast_enrichment_summary(
    auc_rows: list[dict[str, Any]],
    win_rate_rows: list[dict[str, Any]],
    time_rows: list[dict[str, str]],
    config: dict[str, Any],
    output: Path,
    plt: Any,
) -> Path:
    methods = _ordered_methods(auc_rows)
    prevalences = sorted({str(row["prevalence"]) for row in auc_rows}, key=float)
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.4))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    _plot_overall_auc_bars(
        ax_a,
        auc_rows,
        methods,
        prevalences,
        window="1h",
        ylabel="median log2 AEF AUC",
        title="Overall 1-hour enrichment",
    )
    _plot_overall_auc_bars(
        ax_b,
        auc_rows,
        methods,
        prevalences,
        window="15m",
        ylabel="median log2 AEF AUC",
        title="Early enrichment (15 min)",
    )
    _plot_overall_time_curve(ax_c, time_rows, config, methods)
    _plot_overall_win_rate_bars(ax_d, win_rate_rows, methods, prevalences, window="1h")

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=max(1, len(methods)), frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_selected_spikein_absolute_enrichment(
    auc_rows: list[dict[str, Any]],
    unit_auc_rows: list[dict[str, Any]],
    time_rows: list[dict[str, str]],
    config: dict[str, Any],
    prevalence: str,
    output: Path,
    plt: Any,
) -> Path:
    methods = _ordered_methods(auc_rows)
    windows = ["30m", "1h"]
    absolute_win_rows = _paired_win_rate_rows(unit_auc_rows, config, value_field="common_control_aef_auc")
    fig, (ax_trajectory, ax_auc, ax_wins) = plt.subplots(1, 3, figsize=(16.0, 5.0))

    _plot_selected_absolute_time_curve(ax_trajectory, time_rows, prevalence, methods)
    _plot_selected_auc_window_bars(
        ax_auc,
        auc_rows,
        prevalence,
        methods,
        windows,
        field="median_common_control_aef_auc",
        ylabel="median absolute AEF AUC",
        title="Median absolute AEF AUC",
    )
    _plot_selected_auc_window_bars(
        ax_wins,
        absolute_win_rows,
        prevalence,
        methods,
        windows,
        field="win_rate",
        ylabel="paired win rate",
        title="Paired absolute AEF AUC wins",
        ylim=(0.0, 1.05),
    )

    handles, labels = ax_trajectory.get_legend_handles_labels()
    fig.suptitle(f"Absolute enrichment at {_spike_in_percent_text(prevalence)}% spike-in", fontsize=15)
    fig.legend(handles, labels, loc="lower center", ncol=max(1, len(methods)), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_selected_absolute_auc_boxplot(
    unit_auc_rows: list[dict[str, Any]],
    pairwise_rows: list[dict[str, Any]],
    prevalence: str,
    output: Path,
    plt: Any,
) -> Path:
    genome_rows = _selected_genome_level_auc_rows(unit_auc_rows, prevalence)
    methods = _ordered_methods(genome_rows)
    windows = ["30m", "1h"]
    colors = _method_colors(methods)
    fig, axes = plt.subplots(1, len(windows), figsize=(5.6 * len(windows), 5.2), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, window in zip(axes, windows):
        data = [
            [
                _float_value(row.get("common_control_aef_auc"))
                for row in genome_rows
                if str(row["window"]) == window and str(row["method"]) == method
            ]
            for method in methods
        ]
        data = [[value for value in values if math.isfinite(value)] for values in data]
        positions = np.arange(1, len(methods) + 1)
        display_limit = _boxplot_display_limit(data)
        box = ax.boxplot(
            data,
            positions=positions,
            widths=0.55,
            patch_artist=True,
            showmeans=True,
            showfliers=False,
            meanline=False,
            medianprops={"color": "black", "linewidth": 1.4},
            meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 4},
        )
        for patch, method in zip(box["boxes"], methods):
            patch.set_facecolor(colors[method])
            patch.set_alpha(0.72)
        for idx, values in enumerate(data, start=1):
            visible_values = [value for value in values if value <= display_limit]
            jitter = _deterministic_jitter(len(visible_values), width=0.10)
            ax.scatter(np.asarray([idx] * len(visible_values), dtype=float) + jitter, visible_values, s=14, color="0.18", alpha=0.42, linewidths=0)
        _annotate_outlier_counts(ax, data, positions, display_limit)
        ax.set_title(f"{window} absolute AEF AUC", pad=18)
        ax.set_xticks(positions)
        ax.set_xticklabels([_method_label(method) for method in methods], rotation=20, ha="right")
        ax.set_ylabel("seed-averaged genome-level absolute AEF AUC")
        ax.grid(True, axis="y", alpha=0.25)
        ax.text(
            0.99,
            0.02,
            "^n = high outliers above display limit",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            color="0.35",
        )
        _annotate_selected_pairwise_stars(ax, pairwise_rows, window, methods, data, display_limit=display_limit)
    fig.suptitle(f"Genome-level absolute AEF AUC at {_spike_in_percent_text(prevalence)}% spike-in", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_virocatch_best_claim_three_plots(
    unit_auc_rows: list[dict[str, Any]],
    pairwise_rows: list[dict[str, Any]],
    time_rows: list[dict[str, str]],
    config: dict[str, Any],
    prevalence: str,
    output: Path,
    plt: Any,
    *,
    annotate: bool = True,
    annotate_stats: bool | None = None,
    hide_axis_labels: bool = False,
    hide_panel_titles: bool = False,
    hide_figure_title: bool = False,
    x_tick_label_size: int | None = None,
    y_tick_label_size: int | None = None,
    legend_font_size: int | None = None,
    spine_width: float | None = None,
) -> Path:
    genome_rows = _selected_genome_level_auc_rows(unit_auc_rows, prevalence, windows=CLAIM_FIGURE_WINDOWS)
    methods = _ordered_methods(genome_rows)
    win_rows = _paired_win_rate_rows_from_genome_auc(genome_rows, config)
    colors = _method_colors(methods)

    fig = plt.figure(figsize=(14.6, 5.8))
    grid = fig.add_gridspec(1, 3, width_ratios=CLAIM_FIGURE_WIDTH_RATIOS, wspace=0.18)
    ax_trajectory = fig.add_subplot(grid[0, 0])
    ax_box = fig.add_subplot(grid[0, 1])
    ax_wins = fig.add_subplot(grid[0, 2])

    _plot_selected_absolute_time_curve(ax_trajectory, time_rows, prevalence, methods)
    show_stats = annotate if annotate_stats is None else annotate_stats
    _plot_claim_auc_boxplot(
        ax_box,
        genome_rows,
        pairwise_rows,
        methods,
        colors,
        annotate_values=annotate,
        annotate_stats=show_stats,
    )
    _plot_claim_win_rate_bars(ax_wins, win_rows, prevalence, methods, colors, annotate=annotate)
    if hide_axis_labels:
        for ax in (ax_trajectory, ax_box, ax_wins):
            ax.set_xlabel("")
            ax.set_ylabel("")
    if hide_panel_titles:
        for ax in (ax_trajectory, ax_box, ax_wins):
            ax.set_title("")
    if x_tick_label_size is not None:
        for ax in (ax_trajectory, ax_box, ax_wins):
            ax.tick_params(axis="x", labelsize=x_tick_label_size)
    if y_tick_label_size is not None:
        for ax in (ax_trajectory, ax_box, ax_wins):
            ax.tick_params(axis="y", labelsize=y_tick_label_size)
    if spine_width is not None:
        for ax in (ax_trajectory, ax_box, ax_wins):
            for spine in ax.spines.values():
                spine.set_linewidth(spine_width)

    handles, labels = ax_trajectory.get_legend_handles_labels()
    if not hide_figure_title:
        fig.suptitle(f"ViroCatch enrichment advantage at {_spike_in_percent_text(prevalence)}% spike-in", fontsize=15)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=max(1, len(methods)),
        frameon=False,
        fontsize=legend_font_size,
    )
    fig.subplots_adjust(left=0.060, right=0.985, top=0.95 if hide_figure_title else 0.84, bottom=0.18, wspace=0.18)
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_claim_auc_boxplot(
    ax: Any,
    genome_rows: list[dict[str, Any]],
    pairwise_rows: list[dict[str, Any]],
    methods: list[str],
    colors: dict[str, Any],
    *,
    annotate_values: bool = True,
    annotate_stats: bool = True,
) -> None:
    centers = CLAIM_FIGURE_BOX_CENTERS
    offset_step = CLAIM_FIGURE_BOX_OFFSET_STEP
    positions: list[float] = []
    data: list[list[float]] = []
    method_for_position: list[str] = []
    for window in CLAIM_FIGURE_WINDOWS:
        for method_idx, method in enumerate(methods):
            positions.append(centers[window] + (method_idx - (len(methods) - 1) / 2) * offset_step)
            values = [
                _float_value(row.get("common_control_aef_auc"))
                for row in genome_rows
                if str(row["window"]) == window and str(row["method"]) == method
            ]
            data.append([value for value in values if math.isfinite(value)])
            method_for_position.append(method)
    display_limit = _boxplot_display_limit(data)
    box = ax.boxplot(
        data,
        positions=positions,
        widths=CLAIM_FIGURE_BOX_WIDTH,
        patch_artist=True,
        showmeans=True,
        showfliers=False,
        meanline=False,
        medianprops={"color": "black", "linewidth": 1.2},
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 3.5},
    )
    for patch, method in zip(box["boxes"], method_for_position):
        patch.set_facecolor(colors[method])
        patch.set_alpha(0.72)
    for x, values in zip(positions, data):
        visible_values = [value for value in values if value <= display_limit]
        jitter = _deterministic_jitter(len(visible_values), width=0.060)
        ax.scatter(np.asarray([x] * len(visible_values), dtype=float) + jitter, visible_values, s=11, color="0.20", alpha=0.30, linewidths=0)
    if annotate_values:
        _annotate_outlier_counts(ax, data, np.asarray(positions, dtype=float), display_limit)
        _annotate_box_medians(ax, data, np.asarray(positions, dtype=float), display_limit)
    if annotate_stats:
        _annotate_claim_pairwise_stars(ax, pairwise_rows, methods, centers, offset_step, display_limit)
    else:
        lower, _upper = ax.get_ylim()
        span = max(display_limit - lower, 1.0)
        ax.set_ylim(lower, display_limit + span * (0.35 + 0.13 * max(1, len(methods) - 1)))
    ax.set_title("Genome-level AEF AUC", pad=14)
    ax.set_ylabel("seed-averaged absolute AEF AUC")
    ax.set_xticks([centers[window] for window in CLAIM_FIGURE_WINDOWS])
    ax.set_xticklabels(["30 min", "1 hour"])
    margin = offset_step * ((len(methods) - 1) / 2 + 1.25)
    ax.set_xlim(centers[CLAIM_FIGURE_WINDOWS[0]] - margin, centers[CLAIM_FIGURE_WINDOWS[-1]] + margin)
    ax.grid(True, axis="y", alpha=0.25)
    if annotate_values:
        ax.text(
            0.99,
            0.02,
            "^n = high outliers above display limit",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            color="0.35",
        )


def _annotate_claim_pairwise_stars(
    ax: Any,
    pairwise_rows: list[dict[str, Any]],
    methods: list[str],
    centers: dict[str, float],
    offset_step: float,
    display_limit: float,
) -> None:
    if "virocatch" not in methods:
        return
    lower, _upper = ax.get_ylim()
    span = max(display_limit - lower, 1.0)
    viro_idx = methods.index("virocatch")
    ordered = [method for method in methods if method != "virocatch"]
    for window in CLAIM_FIGURE_WINDOWS:
        base = display_limit + span * 0.10
        step = span * 0.11
        viro_x = centers[window] + (viro_idx - (len(methods) - 1) / 2) * offset_step
        for idx, comparator in enumerate(ordered):
            row = _selected_pairwise_row(pairwise_rows, window, "virocatch", comparator)
            if row is None:
                continue
            comp_idx = methods.index(comparator)
            comp_x = centers[window] + (comp_idx - (len(methods) - 1) / 2) * offset_step
            _add_significance_bracket(ax, comp_x, viro_x, base + idx * step, str(row.get("significance", "")))
    ax.set_ylim(lower, display_limit + span * (0.35 + 0.13 * max(1, len(ordered))))


def _plot_claim_win_rate_bars(
    ax: Any,
    win_rows: list[dict[str, Any]],
    prevalence: str,
    methods: list[str],
    colors: dict[str, Any],
    *,
    annotate: bool = True,
) -> None:
    x = np.arange(len(CLAIM_FIGURE_WINDOWS))
    width = 0.78 / max(1, len(methods))
    for idx, method in enumerate(methods):
        values = []
        for window in CLAIM_FIGURE_WINDOWS:
            row = _overall_summary_row(win_rows, prevalence, method, window)
            value = _float_value(row.get("win_rate")) if row else math.nan
            values.append(value)
        bars = ax.bar(
            x + (idx - (len(methods) - 1) / 2) * width,
            values,
            width=width,
            label=_method_label(method),
            color=colors[method],
            alpha=0.9,
        )
        if annotate:
            _annotate_bars(ax, bars, value_format=".2f")
    ax.set_title("Paired AEF AUC wins")
    ax.set_ylabel("paired win rate")
    ax.set_xlabel("AUC window")
    ax.set_xticks(x)
    ax.set_xticklabels(["30 min", "1 hour"])
    ax.set_ylim(0.0, 1.08)
    ax.grid(True, axis="y", alpha=0.25)


def _annotate_selected_pairwise_stars(
    ax: Any,
    pairwise_rows: list[dict[str, Any]],
    window: str,
    methods: list[str],
    data: list[list[float]],
    *,
    display_limit: float,
) -> None:
    if "virocatch" not in methods:
        return
    finite = [value for values in data for value in values if math.isfinite(value)]
    if not finite:
        return
    ymin = min(finite)
    span = max(display_limit - ymin, 1.0)
    base = display_limit + span * 0.10
    step = span * 0.12
    viro_x = methods.index("virocatch") + 1
    ordered = [method for method in methods if method != "virocatch"]
    for idx, comparator in enumerate(ordered):
        row = _selected_pairwise_row(pairwise_rows, window, "virocatch", comparator)
        if row is None:
            continue
        comp_x = methods.index(comparator) + 1
        y = base + idx * step
        _add_significance_bracket(ax, comp_x, viro_x, y, str(row.get("significance", "")))
    lower, _upper = ax.get_ylim()
    ax.set_ylim(lower, base + max(1, len(ordered)) * step + span * 0.55)


def _boxplot_display_limit(data: list[list[float]]) -> float:
    finite = [value for values in data for value in values if math.isfinite(value)]
    if not finite:
        return 1.0
    arr = np.asarray(finite, dtype=float)
    q25, q75 = np.quantile(arr, [0.25, 0.75])
    iqr = q75 - q25
    tukey = q75 + 1.5 * iqr
    return max(float(tukey), float(np.quantile(arr, 0.75)), 1.0)


def _annotate_outlier_counts(ax: Any, data: list[list[float]], positions: np.ndarray, display_limit: float) -> None:
    for x, values in zip(positions, data):
        count = sum(1 for value in values if math.isfinite(value) and value > display_limit)
        if count <= 0:
            continue
        ax.scatter([x], [display_limit], marker="^", color="0.25", s=30, clip_on=False)
        ax.text(x, display_limit, f"+{count}", ha="center", va="bottom", fontsize=8, color="0.25", clip_on=False)


def _annotate_box_medians(ax: Any, data: list[list[float]], positions: np.ndarray, display_limit: float) -> None:
    finite = [value for values in data for value in values if math.isfinite(value)]
    if not finite:
        return
    visible_span = max(display_limit - min(finite), 1.0)
    medians = _box_median_values(data)
    for x, values, median_value in zip(positions, data, medians):
        visible_values = [value for value in values if math.isfinite(value) and value <= display_limit]
        if not visible_values or not math.isfinite(median_value):
            continue
        q75 = float(np.quantile(np.asarray(visible_values, dtype=float), 0.75))
        y = min(display_limit - visible_span * 0.03, q75 + visible_span * 0.04)
        ax.text(
            x,
            y,
            f"M={median_value:.2f}",
            ha="center",
            va="bottom",
            fontsize=7,
            color="0.10",
            rotation=90,
            clip_on=False,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.76, "pad": 0.35},
        )


def _box_median_values(data: list[list[float]]) -> list[float]:
    return [_median_or_nan([value for value in values if math.isfinite(value)]) for values in data]


def _selected_pairwise_row(pairwise_rows: list[dict[str, Any]], window: str, method_a: str, method_b: str) -> dict[str, Any] | None:
    for row in pairwise_rows:
        if str(row.get("window")) == window and str(row.get("method_a")) == method_a and str(row.get("method_b")) == method_b:
            return row
    return None


def _add_significance_bracket(ax: Any, x1: float, x2: float, y: float, label: str) -> None:
    if not label:
        return
    lower, upper = ax.get_ylim()
    span = max(upper - lower, 1.0)
    h = span * 0.025
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="black", linewidth=1.0, clip_on=False)
    ax.text((x1 + x2) / 2, y + h, label, ha="center", va="bottom", fontsize=11, clip_on=False)


def _deterministic_jitter(size: int, *, width: float) -> np.ndarray:
    if size <= 0:
        return np.asarray([], dtype=float)
    if size == 1:
        return np.asarray([0.0], dtype=float)
    return np.linspace(-width, width, size)


def _plot_selected_absolute_time_curve(
    ax: Any,
    rows: list[dict[str, str]],
    prevalence: str,
    methods: list[str],
) -> None:
    by_method_time: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in rows:
        if str(float(row["prevalence"])) != str(float(prevalence)):
            continue
        value = _float_value(row.get("common_control_aef"))
        if math.isfinite(value):
            by_method_time[(str(row["method"]), int(float(row["time_bin"])))].append(value)
    for method in methods:
        times = sorted({time for item_method, time in by_method_time if item_method == method})
        medians = [_median_or_nan(by_method_time[(method, time)]) for time in times]
        ax.plot([time / 60.0 for time in times], medians, marker="o", label=_method_label(method))
    ax.set_xlabel("simulation time (min)")
    ax.set_ylabel("median absolute AEF")
    ax.set_title("Enrichment trajectory")
    ax.grid(True, alpha=0.25)


def _plot_selected_auc_window_bars(
    ax: Any,
    rows: list[dict[str, Any]],
    prevalence: str,
    methods: list[str],
    windows: list[str],
    *,
    field: str,
    ylabel: str,
    title: str,
    ylim: tuple[float, float] | None = None,
) -> None:
    x = np.arange(len(windows))
    width = 0.78 / max(1, len(methods))
    for idx, method in enumerate(methods):
        values = [_overall_summary_value(rows, prevalence, method, window, field) for window in windows]
        bars = ax.bar(x + (idx - (len(methods) - 1) / 2) * width, values, width=width, label=_method_label(method))
        _annotate_bars(ax, bars, value_format=".2f")
    ax.set_xticks(x)
    ax.set_xticklabels(["30 min", "1 hour"])
    ax.set_xlabel("AUC window")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.25)
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        _add_bar_label_headroom(ax)


def _plot_overall_auc_bars(
    ax: Any,
    rows: list[dict[str, Any]],
    methods: list[str],
    prevalences: list[str],
    *,
    window: str,
    ylabel: str,
    title: str,
) -> None:
    x = np.arange(len(prevalences))
    width = 0.78 / max(1, len(methods))
    for idx, method in enumerate(methods):
        values = [
            _overall_summary_value(rows, prevalence, method, window, "median_log2_common_control_aef_auc")
            for prevalence in prevalences
        ]
        bars = ax.bar(x + (idx - (len(methods) - 1) / 2) * width, values, width=width, label=_method_label(method))
        _annotate_bars(ax, bars, value_format=".2f")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{_spike_in_percent_text(prevalence)}%" for prevalence in prevalences])
    ax.set_xlabel("spike-in")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.25)
    _add_bar_label_headroom(ax)


def _plot_overall_time_curve(ax: Any, rows: list[dict[str, str]], config: dict[str, Any], methods: list[str]) -> None:
    primary = str(float(config["grid"].get("primary_prevalence", 0.0001)))
    by_method_time: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in rows:
        if str(float(row["prevalence"])) != primary:
            continue
        value = _float_value(row.get("log2_common_control_aef"))
        if math.isfinite(value):
            by_method_time[(row["method"], int(float(row["time_bin"])))].append(value)
    for method in methods:
        times = sorted({time for item_method, time in by_method_time if item_method == method})
        medians = [_median_or_nan(by_method_time[(method, time)]) for time in times]
        ax.plot([time / 60.0 for time in times], medians, marker="o", label=_method_label(method))
    ax.set_xlabel("simulation time (min)")
    ax.set_ylabel("median log2 AEF")
    ax.set_title(f"Enrichment trajectory at {_spike_in_percent_text(primary)}%")
    ax.grid(True, alpha=0.25)


def _plot_overall_win_rate_bars(
    ax: Any,
    rows: list[dict[str, Any]],
    methods: list[str],
    prevalences: list[str],
    *,
    window: str,
) -> None:
    x = np.arange(len(prevalences))
    width = 0.78 / max(1, len(methods))
    for idx, method in enumerate(methods):
        values = [_overall_summary_value(rows, prevalence, method, window, "win_rate") for prevalence in prevalences]
        bars = ax.bar(x + (idx - (len(methods) - 1) / 2) * width, values, width=width, label=_method_label(method))
        _annotate_bars(ax, bars, value_format=".2f")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{_spike_in_percent_text(prevalence)}%" for prevalence in prevalences])
    ax.set_xlabel("spike-in")
    ax.set_ylabel("paired win rate")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Paired 1-hour AUC wins")
    ax.grid(True, axis="y", alpha=0.25)


def _plot_overall_fp_precision_secondary(
    replicate_rows: list[dict[str, str]],
    _unit_auc_rows: list[dict[str, Any]],
    output: Path,
    plt: Any,
) -> Path:
    methods = _ordered_methods(replicate_rows)
    prevalences = sorted({str(row["prevalence"]) for row in replicate_rows}, key=float)
    fig, (ax_fp, ax_precision) = plt.subplots(1, 2, figsize=(10.5, 4.5))
    _plot_replicate_stat_bars(
        ax_fp,
        replicate_rows,
        methods,
        prevalences,
        field="fp",
        ylabel="median accepted wastewater FPs",
        title="False-positive burden",
        value_format=".0f",
    )
    _plot_replicate_stat_bars(
        ax_precision,
        replicate_rows,
        methods,
        prevalences,
        field="precision",
        ylabel="median precision",
        title="Precision",
        value_format=".2f",
    )
    handles, labels = ax_fp.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=max(1, len(methods)), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_replicate_stat_bars(
    ax: Any,
    rows: list[dict[str, str]],
    methods: list[str],
    prevalences: list[str],
    *,
    field: str,
    ylabel: str,
    title: str,
    value_format: str,
) -> None:
    x = np.arange(len(prevalences))
    width = 0.78 / max(1, len(methods))
    for idx, method in enumerate(methods):
        values = [_overall_method_stat(rows, prevalence, method, field, stat="median") for prevalence in prevalences]
        bars = ax.bar(x + (idx - (len(methods) - 1) / 2) * width, values, width=width, label=_method_label(method))
        _annotate_bars(ax, bars, value_format=value_format)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{_spike_in_percent_text(prevalence)}%" for prevalence in prevalences])
    ax.set_xlabel("spike-in")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.25)
    _add_bar_label_headroom(ax)


def _plot_pores_over_time_primary_spikein(rows: list[dict[str, str]], config: dict[str, Any], output: Path, plt: Any) -> Path:
    primary = _primary_prevalence(rows, config)
    primary_rows = [row for row in rows if str(float(row["prevalence"])) == str(float(primary))]
    methods = _ordered_methods(primary_rows)
    metrics = [("active_pores", "assigned pores"), ("unblock_actions", "unblock actions per bin"), ("stop_receiving_actions", "stop-receiving actions per bin")]
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 9.4), sharex=True)
    control_by_time: dict[int, list[float]] = defaultdict(list)
    method_by_metric_time: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for row in primary_rows:
        time = int(float(row["time_bin"]))
        condition = str(row["condition"])
        if condition == "control":
            control_by_time[time].append(_float_value(row.get("active_pores")))
            continue
        method = str(row["method"])
        for metric, _ylabel in metrics:
            value = _float_value(row.get(metric))
            if math.isfinite(value):
                method_by_metric_time[(method, metric, time)].append(value)
    for ax, (metric, ylabel) in zip(axes, metrics):
        if metric == "active_pores":
            control_times = sorted(control_by_time)
            control_values = [_median_or_nan(control_by_time[time]) for time in control_times]
            ax.plot(control_times, control_values, color="0.35", linestyle="--", linewidth=2.0, label="control")
        for method in methods:
            times = sorted({time for item_method, item_metric, time in method_by_metric_time if item_method == method and item_metric == metric})
            values = [_median_or_nan(method_by_metric_time[(method, metric, time)]) for time in times]
            ax.plot(times, values, marker="o", label=_method_label(method))
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
    axes[0].set_title(f"Pores and actions over time at {_spike_in_title(primary)}")
    axes[-1].set_xlabel("simulation time (s)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_spike_coverage(rows: list[dict[str, str]], config: dict[str, Any], output: Path, plt: Any) -> Path:
    methods = _ordered_methods(rows)
    ani_bins = _ordered_ani_bins(row["ani_bin"] for row in rows)
    width = 0.8 / max(1, len(methods))
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    x = np.arange(len(ani_bins))
    primary = _primary_prevalence(rows, config)
    for idx, method in enumerate(methods):
        values = [_aggregate_value(rows, ani_bin, primary, method, "median_final_spike_coverage") for ani_bin in ani_bins]
        bars = ax.bar(x + (idx - (len(methods) - 1) / 2) * width, values, width=width, label=_method_label(method))
        _annotate_bars(ax, bars, value_format=".2f")
    ax.set_xticks(x)
    ax.set_xticklabels(ani_bins, rotation=45, ha="right")
    ax.set_ylabel("median final spike coverage (x)")
    ax.set_title(f"Spike coverage at {_spike_in_title(primary)}")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=False)
    _add_bar_label_headroom(ax)
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_spike_coverage_with_all_ani_stat(rows: list[dict[str, str]], replicate_rows: list[dict[str, str]], config: dict[str, Any], output: Path, plt: Any, *, stat: str) -> Path:
    return _plot_bar_with_all_ani_stat(
        rows,
        replicate_rows,
        config,
        output,
        plt,
        aggregate_field="median_final_spike_coverage",
        replicate_field="final_spike_coverage",
        ylabel=f"median per-bin / {stat} all-ANI final spike coverage (x)",
        title_prefix="Spike coverage",
        value_format=".2f",
        stat=stat,
    )


def _plot_fp_burden(rows: list[dict[str, str]], config: dict[str, Any], output: Path, plt: Any) -> Path:
    methods = _ordered_methods(rows)
    ani_bins = _ordered_ani_bins(row["ani_bin"] for row in rows)
    width = 0.8 / max(1, len(methods))
    primary = _primary_prevalence(rows, config)
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    x = np.arange(len(ani_bins))
    for idx, method in enumerate(methods):
        values = [_aggregate_value(rows, ani_bin, primary, method, "median_fp") for ani_bin in ani_bins]
        bars = ax.bar(x + (idx - (len(methods) - 1) / 2) * width, values, width=width, label=_method_label(method))
        _annotate_bars(ax, bars, value_format=".0f")
    ax.set_xticks(x)
    ax.set_xticklabels(ani_bins, rotation=45, ha="right")
    ax.set_ylabel("median accepted wastewater FPs")
    ax.set_title(f"False-positive burden at {_spike_in_title(primary)}")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=False)
    _add_bar_label_headroom(ax)
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_fp_burden_with_all_ani_stat(rows: list[dict[str, str]], replicate_rows: list[dict[str, str]], config: dict[str, Any], output: Path, plt: Any, *, stat: str) -> Path:
    return _plot_bar_with_all_ani_stat(
        rows,
        replicate_rows,
        config,
        output,
        plt,
        aggregate_field="median_fp",
        replicate_field="fp",
        ylabel=f"median per-bin / {stat} all-ANI accepted wastewater FPs",
        title_prefix="False-positive burden",
        value_format=".0f",
        stat=stat,
    )


def _plot_bar_with_all_ani_stat(
    rows: list[dict[str, str]],
    replicate_rows: list[dict[str, str]],
    config: dict[str, Any],
    output: Path,
    plt: Any,
    *,
    aggregate_field: str,
    replicate_field: str,
    ylabel: str,
    title_prefix: str,
    value_format: str,
    stat: str,
) -> Path:
    methods = _ordered_methods(rows)
    ani_bins = _ordered_ani_bins(row["ani_bin"] for row in rows)
    categories = [*ani_bins, f"All ANI\n{stat}"]
    width = 0.8 / max(1, len(methods))
    primary = _primary_prevalence(rows, config)
    fig, ax = plt.subplots(figsize=(10.0, 5.0))
    x = np.arange(len(categories))
    for idx, method in enumerate(methods):
        values = [_aggregate_value(rows, ani_bin, primary, method, aggregate_field) for ani_bin in ani_bins]
        values.append(_overall_method_stat(replicate_rows, primary, method, replicate_field, stat=stat))
        bars = ax.bar(x + (idx - (len(methods) - 1) / 2) * width, values, width=width, label=_method_label(method))
        _annotate_bars(ax, bars, value_format=value_format)
    ax.axvline(len(ani_bins) - 0.5, color="0.55", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title_prefix} at {_spike_in_title(primary)}")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=False)
    _add_bar_label_headroom(ax)
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_precision_f1_vs_aef(rows: list[dict[str, str]], output: Path, plt: Any) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.4), sharex=True, sharey=True)
    for method in _ordered_methods(rows):
        method_rows = [row for row in rows if row["method"] == method]
        x = [_float_value(row.get("log2_common_control_aef")) for row in method_rows]
        precision = [_float_value(row.get("precision")) for row in method_rows]
        f1 = [_float_value(row.get("f1")) for row in method_rows]
        ax1.scatter(x, precision, s=18, alpha=0.65, label=_method_label(method))
        ax2.scatter(x, f1, s=18, alpha=0.65, label=_method_label(method))
    ax1.set_title("Precision")
    ax2.set_title("F1")
    for ax in (ax1, ax2):
        ax.set_xlabel("final log2 common-control AEF")
        ax.grid(True, alpha=0.25)
    ax1.set_ylabel("score")
    ax2.legend(frameon=False)
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _pore_state_rows_for_run(seqsum_rows: list[dict[str, str]], action_rows: list[dict[str, str]], channel_condition: dict[Any, str], time_bin: int, final_time: int) -> list[dict[str, Any]]:
    conditions = _ordered_conditions({condition: {} for condition in set(channel_condition.values())})
    events: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for row in seqsum_rows:
        condition = _condition_for_channel(row.get("channel", ""), channel_condition)
        start = float(row.get("start_time", 0) or 0)
        end = start + float(row.get("duration", 0) or 0)
        events[condition].append((start, 1))
        events[condition].append((end, -1))
    for condition in conditions:
        events[condition].sort(key=lambda item: item[0])
    action_bins = _action_bins(action_rows, time_bin)
    active_by_condition = {condition: 0 for condition in conditions}
    event_index = {condition: 0 for condition in conditions}
    out: list[dict[str, Any]] = []
    for label in range(time_bin, final_time + time_bin, time_bin):
        bin_idx = int(label // time_bin) - 1
        for condition in conditions:
            condition_events = events.get(condition, [])
            idx = event_index[condition]
            while idx < len(condition_events) and condition_events[idx][0] <= label:
                active_by_condition[condition] += condition_events[idx][1]
                idx += 1
            event_index[condition] = idx
            out.append(
                {
                    "time_bin": int(label),
                    "condition": condition,
                    "active_pores": active_by_condition[condition],
                    "unblock_actions": action_bins[(bin_idx, condition, "unblock")],
                    "stop_receiving_actions": action_bins[(bin_idx, condition, "stop_receiving")],
                }
            )
    return out


def _pore_state_rows_from_channel_status(status_rows: list[dict[str, str]], paths: dict[str, Path], time_bin: int, final_time: int) -> list[dict[str, Any]]:
    condition_counts: dict[str, int] = defaultdict(int)
    for row in status_rows:
        condition_counts[str(row.get("condition", "unknown") or "unknown")] += 1
    conditions = _ordered_conditions({condition: {} for condition in condition_counts})
    action_bins = _action_bins_from_paths(paths, time_bin)
    out: list[dict[str, Any]] = []
    for label in range(time_bin, final_time + time_bin, time_bin):
        bin_idx = int(label // time_bin) - 1
        for condition in conditions:
            out.append(
                {
                    "time_bin": int(label),
                    "condition": condition,
                    "active_pores": condition_counts.get(condition, 0),
                    "unblock_actions": action_bins[(bin_idx, condition, "unblock")],
                    "stop_receiving_actions": action_bins[(bin_idx, condition, "stop_receiving")],
                }
            )
    return out


def _action_bins_from_paths(paths: dict[str, Path], time_bin: int) -> dict[tuple[int, str, str], int]:
    path = _existing_plain_or_gzip(paths["action_log"]) or _existing_plain_or_gzip(paths["legacy_action_log"])
    action_bins: dict[tuple[int, str, str], int] = defaultdict(int)
    if path is None:
        return action_bins
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        header = [name.strip() for name in handle.readline().rstrip("\n").split("\t")]
        index = {name: idx for idx, name in enumerate(header)}
        time_idx = index.get("time")
        condition_idx = index.get("condition")
        action_idx = index.get("action")
        if time_idx is None or condition_idx is None or action_idx is None:
            return action_bins
        max_idx = max(time_idx, condition_idx, action_idx)
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= max_idx:
                continue
            bin_idx = int(float(parts[time_idx] or 0) // time_bin)
            condition = parts[condition_idx].strip() or "unknown"
            action = parts[action_idx].strip()
            action_bins[(bin_idx, condition, action)] += 1
    return action_bins


def _action_bins(action_rows: list[dict[str, str]], time_bin: int) -> dict[tuple[int, str, str], int]:
    action_bins: dict[tuple[int, str, str], int] = defaultdict(int)
    for row in action_rows:
        bin_idx = int(float(row.get("time", 0) or 0) // time_bin)
        condition = str(row.get("condition", "unknown") or "unknown")
        action = str(row.get("action", "") or "")
        action_bins[(bin_idx, condition, action)] += 1
    return action_bins


def _grid_pore_rows(run: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "ani_bin": run["ani_bin"],
            "spike_accession": run["accession"],
            "prevalence": run["prevalence"],
            "spike_in_percent": _spike_in_percent_text(run["prevalence"]),
            "seed": run["seed"],
            "method": run["method"],
            "run_root": run["run_root"],
            **row,
        }
        for row in run.get("pore_states", [])
    ]


def _active_prevalence_rows(rows: list[dict[str, str]], config: dict[str, Any]) -> list[dict[str, str]]:
    active = {str(float(value)) for value in config["grid"]["prevalences"]}
    return [row for row in rows if str(float(row["prevalence"])) in active]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    try:
        import yaml

        with open(path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(data, handle, sort_keys=False)
    except ImportError:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _ensure_writable(path: Path, force: bool) -> None:
    if path.exists() and not force:
        raise RuntimeError(f"Output already exists: {path}. Use --force to overwrite.")


def _find_row(rows: list[dict[str, str]], *, ani_bin: str, prevalence: str, method: str) -> dict[str, str] | None:
    for row in rows:
        if row["ani_bin"] == ani_bin and row["prevalence"] == prevalence and row["method"] == method:
            return row
    return None


def _aggregate_value(rows: list[dict[str, str]], ani_bin: str, prevalence: str, method: str, field: str) -> float:
    row = _find_row(rows, ani_bin=ani_bin, prevalence=prevalence, method=method)
    return _float_value(row.get(field)) if row else math.nan


def _overall_method_mean(rows: list[dict[str, Any]], prevalence: str, method: str, field: str) -> float:
    return _overall_method_stat(rows, prevalence, method, field, stat="mean")


def _overall_method_stat(rows: list[dict[str, Any]], prevalence: str, method: str, field: str, *, stat: str) -> float:
    values = _finite_values(
        row.get(field)
        for row in rows
        if str(float(row["prevalence"])) == str(float(prevalence)) and str(row["method"]) == method
    )
    if stat == "median":
        return _median_or_nan(values)
    return _mean(values)


def _overall_summary_value(rows: list[dict[str, Any]], prevalence: str, method: str, window: str, field: str) -> float:
    row = _overall_summary_row(rows, prevalence, method, window)
    return _float_value(row.get(field)) if row else math.nan


def _overall_summary_row(rows: list[dict[str, Any]], prevalence: str, method: str, window: str) -> dict[str, Any] | None:
    for row in rows:
        if (
            str(float(row["prevalence"])) == str(float(prevalence))
            and str(row["method"]) == method
            and str(row["window"]) == window
        ):
            return row
    return None


def _annotate_bars(ax: Any, bars: Any, *, value_format: str, rotation: float = 0) -> None:
    for bar in bars:
        value = float(bar.get_height())
        if not math.isfinite(value):
            continue
        ax.annotate(
            format(value, value_format),
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=rotation,
            clip_on=False,
        )


def _add_bar_label_headroom(ax: Any, fraction: float = 0.08) -> None:
    lower, upper = ax.get_ylim()
    span = upper - lower
    ax.set_ylim(lower, upper + span * fraction)


def _primary_prevalence(rows: list[dict[str, Any]], config: dict[str, Any] | None = None) -> str:
    prevalences = sorted({str(row["prevalence"]) for row in rows}, key=float)
    if config is not None and config.get("grid", {}).get("primary_prevalence") is not None:
        configured = str(float(config["grid"]["primary_prevalence"]))
        if configured not in {str(float(prevalence)) for prevalence in prevalences}:
            raise RuntimeError(f"Configured primary prevalence {configured} is absent from summary rows")
        return configured
    return prevalences[1] if len(prevalences) > 1 else prevalences[0]


def _selected_plot_prevalence(
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    selected_prevalence: float | None,
) -> str:
    if selected_prevalence is None:
        return _primary_prevalence(rows, config)
    selected = str(float(selected_prevalence))
    available = {str(float(row["prevalence"])) for row in rows}
    if selected not in available:
        available_percent = ", ".join(f"{_spike_in_percent_text(value)}%" for value in sorted(available, key=float))
        raise RuntimeError(
            f"Requested spike-in {_spike_in_percent_text(selected)}% is absent from summary rows. "
            f"Available spike-ins: {available_percent}"
        )
    return selected


def _ordered_methods(rows: list[dict[str, Any]]) -> list[str]:
    observed = {str(row["method"]) for row in rows}
    preferred = ["minimap2", "cnn", "virocatch"]
    return [method for method in preferred if method in observed] + sorted(observed - set(preferred))


def _method_colors(methods: list[str]) -> dict[str, Any]:
    palette = {
        "minimap2": "#1f77b4",
        "cnn": "#ff7f0e",
        "virocatch": "#2ca02c",
    }
    fallback = ["#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
    out = {}
    extra_idx = 0
    for method in methods:
        if method in palette:
            out[method] = palette[method]
        else:
            out[method] = fallback[extra_idx % len(fallback)]
            extra_idx += 1
    return out


def _method_sort_key(method: str) -> tuple[int, str]:
    preferred = ["minimap2", "cnn", "virocatch"]
    return (preferred.index(method) if method in preferred else len(preferred), method)


def _method_label(method: Any) -> str:
    text = str(method)
    return CLASSIFIER_MODE_LABELS.get(text.lower(), text)


def _spike_in_percent_text(prevalence: Any) -> str:
    percent = float(prevalence) * 100.0
    return f"{percent:.4f}".rstrip("0").rstrip(".")


def _spike_in_title(prevalence: Any) -> str:
    return f"spike-in={_spike_in_percent_text(prevalence)}%"


def _spike_in_plot_slug(prevalence: Any) -> str:
    return f"{_spike_in_percent_text(prevalence).replace('.', 'p')}pct"


def _window_label(seconds: int) -> str:
    if int(seconds) == 900:
        return "15m"
    if int(seconds) == 1800:
        return "30m"
    if int(seconds) == 3600:
        return "1h"
    return f"{int(seconds)}s"


def _window_seconds(label: str) -> int:
    text = str(label)
    if text == "15m":
        return 900
    if text == "30m":
        return 1800
    if text == "1h":
        return 3600
    if text.endswith("s"):
        return int(float(text[:-1]))
    raise ValueError(f"Unknown AUC window label: {label}")


def _window_sort_key(label: str) -> int:
    try:
        return _window_seconds(label)
    except ValueError:
        return 10**9


def _ordered_conditions(values: dict[Any, Any]) -> list[str]:
    observed = {str(condition) for condition in values}
    observed.add("control")
    ordered = ["control"]
    ordered.extend(sorted(condition for condition in observed if condition != "control"))
    return ordered


def _ordered_ani_bins(values: Iterable[str]) -> list[str]:
    return sorted(set(values), key=_ani_sort_key)


def _ani_sort_key(value: str) -> float:
    try:
        return float(str(value).split("-", 1)[0])
    except ValueError:
        return 999.0


def _slug(value: Any) -> str:
    return "".join(char if char.isalnum() else "_" for char in str(value)).strip("_").lower()


def _prevalence_slug(value: float) -> str:
    text = f"{float(value):.8f}".rstrip("0").rstrip(".")
    return text.replace(".", "p")


def _int_value(value: Any) -> int:
    try:
        return int(float(value or 0))
    except ValueError:
        return 0


def _float_value(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _fraction(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def _fmt_float(value: float) -> str:
    return f"{float(value):.8f}" if math.isfinite(float(value)) else ""


def _finite_values(values: Iterable[Any]) -> list[float]:
    out = []
    for value in values:
        parsed = _float_value(value)
        if math.isfinite(parsed):
            out.append(parsed)
    return out


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else math.nan


def _median_or_nan(values: list[float]) -> float:
    return float(median(values)) if values else math.nan


def _quantile(values: list[float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q)) if values else math.nan


def _import_matplotlib_pyplot() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for plotting AEF grid outputs.") from exc
    return plt
