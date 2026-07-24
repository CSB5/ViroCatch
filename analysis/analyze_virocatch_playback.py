#!/usr/bin/env python3
"""Analyse a ViroCatch (Minimap2 + CNN) readfish playback run by barcode.

AEF is intentionally identical to analyze_minimap_playback:

    AEF(t) = [adaptive target bases(t) / adaptive total bases(t)] /
             [control target bases(t) / control total bases(t)]

All bases sequenced before a read finishes contribute to the denominators,
including rejected and truncated reads. Conditions are assigned from each
channel's fixed readfish condition, so reads absent from the per-read log are
not dropped. Decision reporting follows the minimap-only analysis and keeps
three layers separate: the last genuine ViroCatch classifier call, the issued
readfish policy action, and the observed sequencing end reason.
Classifier-call-only diagnostics combine the Minimap2 and CNN stages;
``virus`` and ``non_virus`` are their positive and negative calls.
Barcode-level viral/non-viral outputs are written once per barcode, while AEF
and coverage remain species-specific.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import analyze_minimap_playback as common


VIROCATCH_POSITIVE_MODES = {"virus"}
VIROCATCH_NEGATIVE_MODES = {"non_virus"}
VIROCATCH_CLASSIFIED_MODES = VIROCATCH_POSITIVE_MODES | VIROCATCH_NEGATIVE_MODES

# Keep one implementation of the corrected formula so the two scripts cannot drift.
cumulative_aef_and_coverage = common.cumulative_aef_and_coverage


def build_parser() -> argparse.ArgumentParser:
    parser = common.build_parser()
    parser.description = "Barcode-specific ViroCatch playback analysis with corrected target-fraction AEF."
    parser.epilog = """
Example:
  %(prog)s --playback-dir RUN_DIR --readfish-dir READFISH_DIR \\
    --output-dir OUTPUT_DIR --truth-reference REFERENCE.fasta \\
    --analysis-group Enterovirus_68__contig001=barcode10,barcode11 \\
    --analysis-group Rhinovirus_89__contig001=barcode16,barcode17
"""
    parser.set_defaults(adaptive_condition="virocatch", adaptive_label="virocatch", run_label="ViroCatch")
    return parser


def find_recursive(root: Path, patterns: Sequence[str], label: str, required: bool = True) -> Path | None:
    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(root.rglob(pattern))
    matches = sorted({path.resolve() for path in matches if path.is_file()})
    if not matches and not required:
        return None
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {label} below {root}, found {len(matches)}: {matches}")
    return matches[0]


def resolve_inputs(args: argparse.Namespace) -> dict[str, Path | None]:
    playback_input = args.playback_dir.resolve()
    readfish_input = args.readfish_dir.resolve()
    sequencing_summary = args.sequencing_summary.resolve() if args.sequencing_summary else find_recursive(
        playback_input, ["sequencing_summary*.txt", "sequencing_summary*.tsv"], "sequencing summary"
    )
    readfish_tsv = args.readfish_tsv.resolve() if args.readfish_tsv else find_recursive(
        readfish_input, ["*readfish*.tsv"], "readfish TSV"
    )
    readfish_log = args.readfish_log.resolve() if args.readfish_log else find_recursive(
        readfish_input, ["*readfish*.log"], "readfish log", required=False
    )
    paths = {
        "playback_dir": sequencing_summary.parent,
        "readfish_dir": readfish_tsv.parent,
        "sequencing_summary": sequencing_summary,
        "readfish_tsv": readfish_tsv,
        "readfish_log": readfish_log,
        "truth_reference": args.truth_reference.resolve(),
        "output_dir": args.output_dir.resolve(),
    }
    for label in ("playback_dir", "readfish_dir", "sequencing_summary", "readfish_tsv", "truth_reference"):
        path = paths[label]
        if path is None or not path.exists():
            raise FileNotFoundError(f"Missing {label}: {path}")
    return paths


def collapse_readfish_per_read(
    readfish: pd.DataFrame, adaptive_condition: str, adaptive_label: str
) -> pd.DataFrame:
    required = {"client_iteration", "read_in_loop", "read_id", "mode", "condition", "decision", "decision_stage"}
    missing = required - set(readfish.columns)
    if missing:
        raise ValueError(f"Readfish TSV is missing required ViroCatch columns: {sorted(missing)}")
    data = readfish.sort_values(["client_iteration", "read_in_loop"]).copy()
    data["_is_classified_virocatch"] = data["mode"].isin(VIROCATCH_CLASSIFIED_MODES)
    data["_is_minimap2_call"] = data["decision_stage"].eq("minimap2")
    data["_is_cnn_call"] = data["decision_stage"].eq("cnn")
    data["_is_below_min_bases"] = data["decision_stage"].eq("below_min_bases")
    data["_is_above_max_chunks"] = data["mode"].eq("above_max_chunks")
    grouped = data.groupby("read_id", sort=False)
    first = grouped.head(1).set_index("read_id").add_prefix("first_")
    last = grouped.tail(1).set_index("read_id").add_prefix("last_")
    aggregate = grouped.agg(
        n_chunks_seen=("counter", "max"),
        n_log_rows=("read_id", "size"),
        max_chunk_seq_len=("seq_len", "max"),
        any_classified_virocatch=("_is_classified_virocatch", "max"),
        any_minimap2_call=("_is_minimap2_call", "max"),
        any_cnn_call=("_is_cnn_call", "max"),
        any_below_min_bases=("_is_below_min_bases", "max"),
        any_above_max_chunks=("_is_above_max_chunks", "max"),
        mean_decision_time=("decision_time", "mean"),
        max_decision_time=("decision_time", "max"),
    )
    classified_rows = data[data["_is_classified_virocatch"]]
    last_classifier = (
        classified_rows.groupby("read_id", sort=False).last().add_prefix("last_classifier_")
    )
    per_read = aggregate.join(first, how="left").join(last, how="left").join(
        last_classifier, how="left"
    ).reset_index()
    per_read["logged_condition"] = per_read["last_condition"]
    per_read["analysis_condition"] = per_read["logged_condition"].replace({adaptive_condition: adaptive_label})
    per_read["final_mode"] = per_read["last_mode"]
    per_read["final_action"] = per_read["last_decision"]
    per_read["final_decision_stage"] = per_read["last_decision_stage"]
    per_read["classifier_mode"] = per_read["last_classifier_mode"]
    per_read["classifier_action_at_call"] = per_read["last_classifier_decision"]
    per_read["classifier_decision_stage"] = per_read["last_classifier_decision_stage"]
    per_read["classifier_followed_by_timeout"] = (
        per_read["classifier_mode"].notna() & per_read["final_mode"].eq("above_max_chunks")
    )
    per_read["classifier_pred_viral"] = np.where(
        per_read["classifier_mode"].isin(VIROCATCH_POSITIVE_MODES),
        True,
        np.where(per_read["classifier_mode"].isin(VIROCATCH_NEGATIVE_MODES), False, np.nan),
    )
    per_read["readfish_pred_viral"] = per_read["classifier_pred_viral"]
    return per_read


def load_or_build_merged(
    args: argparse.Namespace,
    paths: dict[str, Path | None],
    seq_summary: pd.DataFrame,
    readfish_per_read: pd.DataFrame,
    channel_conditions: dict[int, str],
) -> tuple[pd.DataFrame, Path]:
    """Load post-hoc truth and refresh it with ViroCatch-specific read fields."""
    table_root = Path(paths["output_dir"]) / "tables"
    table_root.mkdir(parents=True, exist_ok=True)
    default_cache = table_root / "virocatch_merged_posthoc_truth.csv"
    cache = args.truth_cache.resolve() if args.truth_cache else default_cache
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists() and not args.rebuild_truth_cache:
        merged = pd.read_csv(cache, low_memory=False)
    else:
        sequence_data = common.read_sequences(Path(paths["playback_dir"]))
        merged = seq_summary.merge(sequence_data, on="read_id", how="left")
        merged = merged.merge(readfish_per_read, on="read_id", how="left")
        merged = common.align_truth(
            merged, Path(paths["truth_reference"]), args.truth_minimap_preset
        )
        merged.to_csv(cache, index=False)

    # Refresh the decision/audit subset so an older truth cache can be reused
    # without repeating alignments or duplicating the full, wide per-read TSV.
    refresh_names = {
        "classifier_mode", "classifier_action_at_call", "classifier_decision_stage",
        "classifier_followed_by_timeout", "classifier_pred_viral", "readfish_pred_viral",
        "final_mode", "final_action", "final_decision_stage", "n_chunks_seen",
        "any_classified_virocatch", "any_minimap2_call", "any_cnn_call",
        "any_below_min_bases", "any_above_max_chunks", "mean_decision_time",
        "max_decision_time",
    }
    refreshed_fields = [
        column for column in readfish_per_read.columns
        if column in refresh_names
        or column.startswith("last_minimap2_")
        or column.startswith("last_cnn_")
    ]
    refresh = readfish_per_read[["read_id", *refreshed_fields]].copy()
    merged = merged.drop(columns=[column for column in refreshed_fields if column in merged.columns])
    merged = merged.merge(refresh, on="read_id", how="left")
    required = {
        "read_id", "channel", "barcode_arrangement", "sequence_length_template",
        "start_time", "species", "truth_mapq", "match_status",
    }
    missing = required - set(merged.columns)
    if missing:
        raise ValueError(f"Truth cache is missing required columns: {sorted(missing)}")
    merged["fixed_condition"] = pd.to_numeric(
        merged["channel"], errors="coerce"
    ).map(channel_conditions)
    unassigned = merged["fixed_condition"].isna()
    if unassigned.any():
        channels = sorted(
            pd.to_numeric(merged.loc[unassigned, "channel"], errors="coerce")
            .dropna().astype(int).unique()
        )
        raise ValueError(
            f"{int(unassigned.sum())} reads could not be assigned by fixed channel condition; "
            f"channels={channels}"
        )
    merged["adaptive_or_control"] = merged["fixed_condition"].where(
        merged["fixed_condition"].isin([args.adaptive_label, "control"]), "unknown"
    )
    merged["start_time_min"] = pd.to_numeric(merged["start_time"], errors="coerce") / 60.0
    merged["sequence_length_template"] = pd.to_numeric(
        merged["sequence_length_template"], errors="coerce"
    ).fillna(0)
    merged["truth_mapq"] = pd.to_numeric(merged["truth_mapq"], errors="coerce").fillna(0)
    return merged, cache


POLICY_OUTCOME_ORDER = common.POLICY_OUTCOME_ORDER
OBSERVED_OUTCOME_ORDER = common.OBSERVED_OUTCOME_ORDER


def add_decision_views(data: pd.DataFrame, target_species: str, mapq_min: int) -> pd.DataFrame:
    """Add barcode-level truth plus classifier, policy, and observed outcome views."""
    result = data.copy()
    result["truth_viral"] = (
        result["match_status"].eq("mapped") & result["truth_mapq"].ge(mapq_min)
    )
    result["truth_target"] = result["truth_viral"] & result["species"].eq(target_species)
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
    result["has_terminal_policy_action"] = result["policy_outcome"].isin(
        ["accepted", "rejection_requested"]
    )
    result["has_classifier_call"] = result["classifier_pred_viral"].notna()
    # Retain the historical all-adaptive operational view as a ViroCatch-only
    # diagnostic: an explicit unblock rejects; all other outcomes keep.
    result["operational_pred_viral"] = ~result["final_action"].eq("unblock")
    return result


def classifier_call_confusion_metrics(data: pd.DataFrame, label: str) -> pd.DataFrame:
    """Metrics restricted to the last genuine ViroCatch classifier call."""
    classified = data[data["classifier_pred_viral"].notna()].copy()
    columns = ["run", "n", "TN", "FP", "FN", "TP", "Precision", "Recall", "Specificity", "F1-score", "Accuracy"]
    if classified.empty:
        return pd.DataFrame(columns=columns)
    classified["pred_viral"] = classified["classifier_pred_viral"].astype(bool)

    def one(group: pd.DataFrame, name: str) -> dict[str, object]:
        truth = group["truth_viral"].astype(bool)
        pred = group["pred_viral"].astype(bool)
        tp = int((truth & pred).sum())
        tn = int((~truth & ~pred).sum())
        fp = int((~truth & pred).sum())
        fn = int((truth & ~pred).sum())
        precision = common.safe_div(tp, tp + fp)
        recall = common.safe_div(tp, tp + fn)
        specificity = common.safe_div(tn, tn + fp)
        f1 = common.safe_div(2 * precision * recall, precision + recall) if not (pd.isna(precision) or pd.isna(recall)) else math.nan
        return {
            "run": name, "n": len(group), "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "Precision": precision, "Recall": recall, "Specificity": specificity,
            "F1-score": f1, "Accuracy": common.safe_div(tp + tn, len(group)),
        }

    rows = [one(classified, f"{label} last ViroCatch classifier call per read")]
    rows.extend(one(group, f"Decision stage: {stage}") for stage, group in classified.groupby("classifier_decision_stage"))
    rows.extend(one(group, f"Classifier mode: {mode}") for mode, group in classified.groupby("classifier_mode"))
    return pd.DataFrame(rows, columns=columns)


def observed_outcome_confusion_metrics(data: pd.DataFrame, label: str) -> pd.DataFrame:
    observed = data[data["observed_outcome"].isin(["completed", "unblock_observed"])].copy()
    columns = ["run", "n", "TN", "FP", "FN", "TP", "Precision", "Recall", "Specificity", "F1-score", "Accuracy"]
    if observed.empty:
        return pd.DataFrame(columns=columns)
    observed["observed_pred_viral"] = observed["observed_outcome"].eq("completed")
    row = common._one_confusion(
        observed, f"{label} observed final outcome", "observed_pred_viral"
    )
    return pd.DataFrame([row], columns=columns)


def plot_barcode_diagnostics(
    barcode_data: pd.DataFrame,
    chunk_data: pd.DataFrame,
    decision_data: pd.DataFrame,
    classifier_metrics: pd.DataFrame,
    barcode: str,
    plot_dir: Path,
) -> None:
    lengths = barcode_data[barcode_data["sequence_length_template"].gt(0)].copy()
    if not lengths.empty:
        upper = lengths["sequence_length_template"].quantile(0.995)
        plt.figure(figsize=(12, 6))
        sns.histplot(data=lengths[lengths["sequence_length_template"].le(upper)], x="sequence_length_template", hue="adaptive_or_control", bins=120, element="step", common_norm=False)
        plt.title(f"Read Length Distribution — {barcode}")
        plt.xlabel("Final read length (bp)")
        common.save_figure(plot_dir / "read_length_distribution.png")

    operational = decision_data
    if not operational.empty:
        matrix = pd.crosstab(
            operational["truth_viral"].astype(bool), operational["operational_pred_viral"]
        ).reindex(index=[False, True], columns=[False, True], fill_value=0)
        plt.figure(figsize=(5.5, 4.5))
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=["Reject", "Keep"], yticklabels=["Nonviral", "Viral"])
        plt.title(f"ViroCatch Operational Keep/Reject Matrix — {barcode}\nAll adaptive reads (n={len(operational):,})")
        plt.xlabel("Operational outcome")
        plt.ylabel("Post-hoc truth")
        common.save_figure(plot_dir / "confusion_matrix_virocatch_operational.png")

    classified = decision_data[decision_data["classifier_pred_viral"].notna()].copy()
    if not classified.empty:
        ordered = classified.sort_values("start_time").copy()
        ordered["tp_read"] = (
            ordered["truth_viral"].astype(bool)
            & ordered["classifier_pred_viral"].astype(bool)
        )
        ordered["tp_cum"] = ordered["tp_read"].cumsum()
        ordered["true_viral_cum"] = ordered["truth_viral"].astype(bool).cumsum()
        ordered["tp_bases_cum"] = (ordered["tp_read"] * ordered["sequence_length_template"]).cumsum()
        ordered["true_viral_bases_cum"] = (ordered["truth_viral"].astype(bool) * ordered["sequence_length_template"]).cumsum()
        ordered["correct_predicted_viral_read_pct"] = 100 * ordered["tp_cum"] / ordered["true_viral_cum"].replace(0, np.nan)
        ordered["correct_predicted_viral_base_pct"] = 100 * ordered["tp_bases_cum"] / ordered["true_viral_bases_cum"].replace(0, np.nan)
        plt.figure(figsize=(11, 5))
        sns.lineplot(data=ordered, x="start_time_min", y="correct_predicted_viral_read_pct", label="Reads")
        sns.lineplot(data=ordered, x="start_time_min", y="correct_predicted_viral_base_pct", label="Bases")
        plt.title(
            f"ViroCatch Viral Recovery Over Time — {barcode}\n"
            "Reads with a genuine classifier call only"
        )
        plt.xlabel("Experiment time (min)")
        plt.ylabel("Cumulative true viral recovered (%)")
        plt.ylim(0, 105)
        common.save_figure(plot_dir / "correct_predicted_viral_through_time.png")

    if not classifier_metrics.empty:
        metric_columns = ["Precision", "Recall", "Specificity", "F1-score", "Accuracy"]
        plot_metrics = classifier_metrics.iloc[[0]].melt(id_vars=["run"], value_vars=metric_columns, var_name="metric", value_name="value")
        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.bar(plot_metrics["metric"], plot_metrics["value"], color=sns.color_palette("colorblind", n_colors=len(plot_metrics)))
        for bar, value in zip(bars, plot_metrics["value"]):
            if pd.notna(value):
                ax.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value * 100:.1f}%", ha="center", fontweight="bold")
        ax.set_ylim(0, 1.12)
        n_classified = int(classifier_metrics.iloc[0]["n"])
        ax.set_title(
            f"ViroCatch Classifier Performance — {barcode}\n"
            f"Genuine classifier calls only (n={n_classified:,})"
        )
        ax.set_ylabel("Metric value")
        common.save_figure(plot_dir / "performance_metrics_comparison.png")

    if not chunk_data.empty:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f"ViroCatch Minimap2 + CNN Diagnostics — {barcode}", fontsize=15)
        sns.countplot(data=chunk_data, y="decision_stage", order=chunk_data["decision_stage"].value_counts().index, ax=axes[0, 0])
        axes[0, 0].set_title("Decision Stage")
        sns.countplot(data=chunk_data, y="mode", order=chunk_data["mode"].value_counts().index, ax=axes[0, 1])
        axes[0, 1].set_title("Readfish Mode")
        cnn = chunk_data[chunk_data["decision_stage"].eq("cnn") & chunk_data["cnn_score"].notna()].copy()
        if cnn.empty:
            axes[1, 0].text(0.5, 0.5, "No CNN calls", ha="center", va="center")
            axes[1, 1].text(0.5, 0.5, "No CNN calls", ha="center", va="center")
        else:
            sns.histplot(data=cnn, x="cnn_score", hue="mode", bins=80, element="step", common_norm=False, ax=axes[1, 0])
            axes[1, 0].set_title("CNN Scores By Final Mode")
            cnn["score_minus_threshold"] = cnn["cnn_score"] - cnn["cnn_threshold"]
            sns.histplot(data=cnn, x="score_minus_threshold", hue="mode", bins=80, element="step", common_norm=False, ax=axes[1, 1])
            axes[1, 1].axvline(0, color="black", linestyle="--", linewidth=1)
            axes[1, 1].set_title("CNN Score Minus Applied Threshold")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(plot_dir / "virocatch_diagnostics.png", dpi=200)
        plt.close()


def plot_barcode_decision_views(
    data: pd.DataFrame, barcode: str, plot_dir: Path
) -> None:
    classified = data[data["classifier_pred_viral"].notna()].copy()
    if not classified.empty:
        matrix = pd.crosstab(
            classified["truth_viral"].astype(bool),
            classified["classifier_pred_viral"].astype(bool),
        ).reindex(index=[False, True], columns=[False, True], fill_value=0)
        plt.figure(figsize=(5.5, 4.5))
        sns.heatmap(
            matrix, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Non-viral", "Viral"],
            yticklabels=["Non-viral", "Viral"],
        )
        plt.title(
            f"ViroCatch Classifier — {barcode} — Viral vs Non-viral\n"
            f"Last genuine classifier call per read (n={len(classified):,})"
        )
        plt.xlabel("Classifier prediction")
        plt.ylabel("Post-hoc truth")
        common.save_figure(
            plot_dir / "confusion_matrix_classifier_last_call_viral_vs_nonviral.png"
        )

    observed = data[data["observed_outcome"].isin(["completed", "unblock_observed"])].copy()
    if not observed.empty:
        observed["observed_pred_viral"] = observed["observed_outcome"].eq("completed")
        matrix = pd.crosstab(
            observed["truth_viral"].astype(bool), observed["observed_pred_viral"].astype(bool)
        ).reindex(index=[False, True], columns=[False, True], fill_value=0)
        plt.figure(figsize=(5.5, 4.5))
        sns.heatmap(
            matrix, annot=True, fmt="d", cmap="Reds",
            xticklabels=["Unblock observed", "Completed"],
            yticklabels=["Non-viral", "Viral"],
        )
        plt.title(
            f"Observed Outcome — {barcode} — Viral vs Non-viral\n"
            f"Completed vs unblock observed (n={len(observed):,})"
        )
        plt.xlabel("Observed outcome")
        plt.ylabel("Post-hoc truth")
        common.save_figure(
            plot_dir / "confusion_matrix_observed_outcome_viral_vs_nonviral.png"
        )

    for category, order, title, filename in [
        ("policy_outcome", POLICY_OUTCOME_ORDER, "Issued Readfish Policy Action", "policy_action_by_viral_truth.png"),
        ("observed_outcome", OBSERVED_OUTCOME_ORDER, "Observed Sequencing End Reason", "observed_outcome_by_viral_truth.png"),
    ]:
        matrix = common.categorical_truth_counts(data, category, order)
        plt.figure(figsize=(max(7, 1.5 * len(order)), 4.5))
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues")
        plt.title(
            f"{title} — {barcode}\nViral vs non-viral, all adaptive reads (n={len(data):,})"
        )
        plt.xlabel(title)
        plt.ylabel("Post-hoc truth")
        plt.xticks(rotation=25, ha="right")
        common.save_figure(plot_dir / filename)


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
        label = "Control" if condition == "control" else "ViroCatch adaptive"
        plt.plot(group["time_bin_min"], group["depth_equivalent_coverage"], label=label)
    plt.title(f"Depth-Equivalent Viral Coverage\nBarcode: {barcode} | Target species: {target_species}")
    plt.xlabel("Experiment time (min)")
    plt.ylabel("Viral coverage")
    plt.legend()
    common.save_figure(plot_dir / f"depth_equivalent_coverage_{common.slug(target_species)}.png")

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
    plt.title(f"Target-Fraction AEF: ViroCatch Adaptive vs Control\nBarcode: {barcode} | Target species: {target_species}")
    plt.xlabel("Experiment time (min)")
    plt.ylabel("AEF")
    common.save_figure(plot_dir / f"absolute_enrichment_factor_{common.slug(target_species)}.png")


def parse_virocatch_timing(log_path: Path | None) -> pd.DataFrame:
    if log_path is None:
        return pd.DataFrame()
    pattern = re.compile(
        r"ViroCatch wrapper timing: reads=(?P<reads>\d+) no_seq=(?P<no_seq>\d+) minimap2=(?P<minimap2>\d+) "
        r"below_min_bases=(?P<below_min_bases>\d+) cnn=(?P<cnn>\d+) cnn_batch_size=(?P<cnn_batch_size>\d+) "
        r"cnn_batches=(?P<cnn_batches>\d+) minimap=(?P<minimap>[0-9.]+)s "
        r"(?:minimap_map=(?P<minimap_map>[0-9.]+)s minimap_rank=(?P<minimap_rank>[0-9.]+)s "
        r"minimap_alignments=(?P<minimap_alignments>\d+) minimap_fallback_reads=(?P<minimap_fallback_reads>\d+) )?"
        r"cnn_tensorize=(?P<cnn_tensorize>[0-9.]+)s "
        r"cnn_transfer=(?P<cnn_transfer>[0-9.]+)s cnn_inference=(?P<cnn_inference>[0-9.]+)s "
        r"cnn_assign=(?P<cnn_assign>[0-9.]+)s cnn_total=(?P<cnn_total>[0-9.]+)s total=(?P<total>[0-9.]+)s"
    )
    rows: list[dict[str, object]] = []
    for line in log_path.read_text(errors="replace").splitlines():
        match = pattern.search(line)
        if not match:
            continue
        row: dict[str, object] = match.groupdict()
        for key in (
            "reads", "no_seq", "minimap2", "below_min_bases", "cnn",
            "cnn_batch_size", "cnn_batches", "minimap_alignments",
            "minimap_fallback_reads",
        ):
            if row[key] is not None:
                row[key] = int(row[key])
        for key in (
            "minimap", "minimap_map", "minimap_rank", "cnn_tensorize",
            "cnn_transfer", "cnn_inference", "cnn_assign", "cnn_total", "total",
        ):
            if row[key] is not None:
                row[key] = float(row[key])
        rows.append(row)
    result = pd.DataFrame(rows)
    if not result.empty:
        result["wrapper_index"] = np.arange(1, len(result) + 1)
        result["cnn_per_read"] = result["cnn_total"] / result["cnn"].replace(0, np.nan)
    return result


def plot_batch_timing(batch: pd.DataFrame, plot_dir: Path) -> None:
    if batch.empty:
        return
    plt.figure(figsize=(11, 5))
    sns.histplot(batch["total"], bins=80, kde=True)
    plt.axvline(0.8, color="red", linestyle="--", label="0.8 s slow-batch threshold")
    plt.title("ViroCatch Readfish Loop Total Time Distribution")
    plt.xlabel("Loop total time (s)")
    plt.legend()
    common.save_figure(plot_dir / "readfish_loop_time_distribution.png")

    plt.figure(figsize=(11, 5))
    plot_components = common.batch_timing_plot_components(batch, "ViroCatch mapper")
    for column, label in plot_components:
        sns.lineplot(data=batch, x="loop_index", y=column, label=label)
    plt.axhline(0.8, color="red", linestyle="--", label="0.8 s threshold")
    plt.title("ViroCatch Readfish Loop Timing Through Run")
    plt.xlabel("Readfish loop index")
    plt.ylabel("Time (s)")
    common.save_figure(plot_dir / "readfish_loop_timing_through_run.png")

    caller_component_columns = [
        column for column, _label in plot_components if column not in {"total", "map"}
    ]
    timing_long = batch.melt(
        id_vars=["loop_index"],
        value_vars=[
            *caller_component_columns,
            "map", "control_time", "decision", "actions", "total",
        ],
        var_name="component", value_name="seconds",
    )
    timing_long["component"] = timing_long["component"].replace(dict(plot_components))
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=timing_long, x="component", y="seconds", showfliers=False)
    plt.xticks(rotation=35, ha="right")
    plt.title("ViroCatch Readfish Timing Components")
    plt.ylabel("Seconds per readfish loop")
    common.save_figure(plot_dir / "virocatch_readfish_timing_components.png")

    plt.figure(figsize=(11, 5))
    sns.scatterplot(data=batch, x="analysis", y="map", alpha=0.45, s=18)
    sns.regplot(data=batch, x="analysis", y="map", scatter=False, color="red", ci=None)
    plt.title("Analysis Reads vs ViroCatch Mapping Time")
    plt.xlabel("Analysis reads in readfish loop")
    plt.ylabel("ViroCatch mapping time (s)")
    common.save_figure(plot_dir / "virocatch_reads_vs_mapping_time.png")


def plot_virocatch_timing(timing: pd.DataFrame, plot_dir: Path) -> None:
    if timing.empty:
        return
    nonempty = timing[timing["reads"].gt(0)].copy()
    if nonempty.empty:
        return
    wrapper_components = [
        column
        for column in (
            "minimap", "minimap_map", "minimap_rank", "cnn_tensorize",
            "cnn_transfer", "cnn_inference", "cnn_assign", "cnn_total", "total",
        )
        if column in nonempty.columns and nonempty[column].notna().any()
    ]
    timing_long = nonempty.melt(
        id_vars=["wrapper_index"],
        value_vars=wrapper_components,
        var_name="component", value_name="seconds",
    )
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=timing_long, x="component", y="seconds", showfliers=False)
    plt.xticks(rotation=35, ha="right")
    plt.title("ViroCatch Wrapper Timing Components")
    plt.ylabel("Seconds per wrapper call")
    common.save_figure(plot_dir / "virocatch_timing_components.png")

    plt.figure(figsize=(11, 5))
    sns.scatterplot(data=nonempty[nonempty["cnn"].gt(0)], x="cnn", y="cnn_total", alpha=0.45, s=18)
    plt.title("CNN Reads vs CNN Total Time")
    plt.xlabel("CNN-classified chunks")
    plt.ylabel("CNN total time (s)")
    common.save_figure(plot_dir / "virocatch_cnn_reads_vs_time.png")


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
    chunk_data = readfish[readfish["read_id"].isin(set(barcode_data["read_id"]))].copy()
    barcode_plot_dir = plot_root / barcode
    barcode_table_dir = table_root / barcode
    target_plot_dir = barcode_plot_dir / common.slug(target_species)
    target_table_dir = barcode_table_dir / common.slug(target_species)
    for directory in (barcode_plot_dir, barcode_table_dir, target_plot_dir, target_table_dir):
        directory.mkdir(parents=True, exist_ok=True)

    target_reference_bases = sum(
        length for contig, length in reference_lengths.items() if species_by_contig.get(contig, contig) == target_species
    )
    if target_reference_bases <= 0:
        available = sorted(set(species_by_contig.values()))
        raise ValueError(f"Target species {target_species!r} is absent from the truth reference. Available labels include: {available[:20]}")
    aef, coverage, target_reads = cumulative_aef_and_coverage(
        barcode_data, target_species, target_reference_bases, args.adaptive_label,
        args.mapq_min, args.time_bin_seconds, args.control_target_pseudocount,
    )
    decision_data = add_decision_views(
        barcode_data[barcode_data["fixed_condition"].eq(args.adaptive_label)].copy(),
        target_species=target_species,
        mapq_min=args.mapq_min,
    )
    classifier_metrics = classifier_call_confusion_metrics(decision_data, args.run_label)
    if write_barcode_decision_outputs:
        classifier_metrics.to_csv(
            barcode_table_dir / "classifier_last_call_metrics_viral_vs_nonviral.csv", index=False
        )
        observed_outcome_confusion_metrics(decision_data, args.run_label).to_csv(
            barcode_table_dir / "observed_outcome_metrics_viral_vs_nonviral.csv", index=False
        )
        common.categorical_truth_counts(
            decision_data, "policy_outcome", POLICY_OUTCOME_ORDER
        ).to_csv(barcode_table_dir / "policy_action_by_viral_truth.csv")
        common.categorical_truth_counts(
            decision_data, "observed_outcome", OBSERVED_OUTCOME_ORDER
        ).to_csv(barcode_table_dir / "observed_outcome_by_viral_truth.csv")
        pd.crosstab(
            decision_data["policy_outcome"], decision_data["observed_outcome"], margins=True
        ).to_csv(barcode_table_dir / "issued_action_vs_observed_outcome.csv")
    classifier_columns = [column for column in [
        "read_id", "channel", "barcode_arrangement", "fixed_condition", "adaptive_or_control",
        "start_time", "start_time_min", "end_reason", "sequence_length_template",
        "species", "truth_mapq", "truth_viral", "truth_target",
        "classifier_mode", "classifier_action_at_call", "classifier_decision_stage",
        "classifier_followed_by_timeout", "classifier_pred_viral",
        "final_mode", "final_action", "final_decision_stage",
        "policy_action", "policy_outcome", "observed_outcome",
        "operational_pred_viral", "has_terminal_policy_action", "has_classifier_call",
        "n_chunks_seen", "any_minimap2_call", "any_cnn_call",
        "last_minimap2_mapped", "last_minimap2_mapq", "last_minimap2_decision",
        "last_cnn_input_length", "last_cnn_threshold_prefix_length", "last_cnn_threshold", "last_cnn_score", "last_cnn_decision",
    ] if column in decision_data.columns]
    if write_barcode_decision_outputs:
        decision_data[classifier_columns].to_csv(
            barcode_table_dir / "decision_audit_viral_vs_nonviral.csv", index=False
        )

    species_slug = common.slug(target_species)
    aef.to_csv(target_table_dir / f"absolute_enrichment_factor_{species_slug}.csv", index=False)
    coverage.to_csv(target_table_dir / f"viral_base_coverage_table_{species_slug}.csv", index=False)
    if args.write_target_reads:
        audit_columns = [column for column in [
            "read_id", "channel", "adaptive_or_control", "start_time", "start_time_min", "end_reason",
            "sequence_length_template", "ref_name", "species", "truth_mapq", "truth_aln_len", "time_bin_sec",
        ] if column in target_reads.columns]
        target_reads[audit_columns].to_csv(target_table_dir / f"target_reads_{species_slug}.csv", index=False)

    summary = pd.DataFrame([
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
    ])
    summary.to_csv(target_table_dir / f"analysis_summary_{species_slug}.csv", index=False)
    if write_barcode_decision_outputs:
        plot_barcode_diagnostics(
            barcode_data, chunk_data, decision_data, classifier_metrics,
            barcode, barcode_plot_dir,
        )
        plot_barcode_decision_views(decision_data, barcode, barcode_plot_dir)
    plot_target_outputs(aef, coverage, barcode, target_species, args.adaptive_label, target_plot_dir, args.plot_pseudocount_aef)


def write_manifest(
    args: argparse.Namespace,
    paths: dict[str, Path | None],
    groups: list[tuple[str, list[str]]],
    channel_conditions: dict[int, str],
    cache: Path,
) -> None:
    manifest = {
        "created_at_unix": time.time(),
        "analysis": "ViroCatch Minimap2 + CNN playback",
        "formula": "(adaptive_target_bases/adaptive_total_bases)/(control_target_bases/control_total_bases)",
        "decision_reporting": {
            "classifier": "barcode-level viral/non-viral prediction from the last genuine ViroCatch virus/non_virus call",
            "policy": "stop_receiving=accepted; unblock=rejection_requested; proceed=continue_unresolved; missing=no_recorded_action",
            "observed": "signal_positive=completed; data_service_unblock_mux_change=unblock_observed; all others=other_end_reason",
            "truth": "viral when mapped to the combined viral reference with post-hoc MAPQ >= mapq_min; otherwise non-viral",
            "operational_extra": "final_action=unblock is rejected/non-viral; every other adaptive read is kept/viral",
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
        "classified_modes": sorted(VIROCATCH_CLASSIFIED_MODES),
        "channel_counts_basis": (
            "unique channels observed in the readfish TSV; a configured channel "
            "with no readfish record is absent"
        ),
        "channel_counts": {str(condition): int(count) for condition, count in pd.Series(channel_conditions).value_counts().items()},
    }
    (Path(paths["output_dir"]) / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    args = build_parser().parse_args()
    if args.mapq_min < 0:
        raise ValueError("--mapq-min must be non-negative")
    if args.time_bin_seconds <= 0:
        raise ValueError("--time-bin-seconds must be greater than zero")
    if args.control_target_pseudocount <= 0:
        raise ValueError("--control-target-pseudocount must be greater than zero")
    groups = common.parse_analysis_groups(args)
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
    readfish_per_read.to_csv(table_root / "virocatch_readfish_per_read.csv", index=False)
    channel_conditions = common.fixed_channel_conditions(readfish, args.adaptive_condition, args.adaptive_label)
    if args.truth_cache is None:
        args.truth_cache = table_root / "virocatch_merged_posthoc_truth.csv"
    full_merged, cache = load_or_build_merged(
        args, paths, seq_summary, readfish_per_read, channel_conditions
    )
    classifier_required = {
        "final_mode", "final_action", "final_decision_stage", "classifier_mode",
        "classifier_pred_viral", "classifier_followed_by_timeout",
    }
    classifier_missing = classifier_required - set(full_merged.columns)
    if classifier_missing:
        raise ValueError(
            f"Truth cache is missing ViroCatch classifier columns {sorted(classifier_missing)}; "
            "rerun with --rebuild-truth-cache or provide a compatible ViroCatch cache"
        )
    reference_lengths, species_by_contig = common.parse_fasta_lengths(Path(paths["truth_reference"]))

    barcodes_with_decision_outputs: set[str] = set()
    for target_species, barcodes in groups:
        for barcode in barcodes:
            print(f"Analysing {barcode} target={target_species}")
            analyse_barcode(
                args, full_merged, readfish, target_species, barcode,
                reference_lengths, species_by_contig, plot_root, table_root,
                barcode not in barcodes_with_decision_outputs,
            )
            barcodes_with_decision_outputs.add(barcode)

    batch_timing = common.parse_batch_timing(paths["readfish_log"])
    if not batch_timing.empty:
        batch_timing.to_csv(table_root / "readfish_batch_timing.csv", index=False)
        plot_batch_timing(batch_timing, plot_root)
    virocatch_timing = parse_virocatch_timing(paths["readfish_log"])
    if not virocatch_timing.empty:
        virocatch_timing.to_csv(table_root / "virocatch_wrapper_timing.csv", index=False)
        plot_virocatch_timing(virocatch_timing, plot_root)
    write_manifest(args, paths, groups, channel_conditions, cache)
    print(f"Saved outputs to {output_dir}")


if __name__ == "__main__":
    main()
