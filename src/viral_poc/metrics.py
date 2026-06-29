from __future__ import annotations

import math
from collections import defaultdict
from typing import Any


def compute_metrics(rows: list[dict[str, Any]], threshold: dict[str, float]) -> list[dict[str, Any]]:
    by_prefix: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_prefix[int(row["prefix_length"])].append(row)
    return [_metrics_for_prefix(prefix, part, threshold) for prefix, part in sorted(by_prefix.items())]


def _metrics_for_prefix(prefix: int, rows: list[dict[str, Any]], threshold: dict[str, float]) -> dict[str, Any]:
    y_true = [int(row["label"]) for row in rows]
    scores = [float(row.get("score", 0.0)) for row in rows]
    y_pred = [int(_passes(row, threshold)) for row in rows]

    tp = sum(1 for y, p in zip(y_true, y_pred) if y == 1 and p == 1)
    tn = sum(1 for y, p in zip(y_true, y_pred) if y == 0 and p == 0)
    fp = sum(1 for y, p in zip(y_true, y_pred) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(y_true, y_pred) if y == 1 and p == 0)

    sensitivity = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    precision = _safe_div(tp, tp + fp)
    f1 = _safe_div(2 * precision * sensitivity, precision + sensitivity)
    fpr = _safe_div(fp, fp + tn)
    fnr = _safe_div(fn, fn + tp)
    mcc = _mcc(tp, tn, fp, fn)
    balanced_accuracy = (sensitivity + specificity) / 2 if not math.isnan(sensitivity + specificity) else math.nan
    before = _safe_div(sum(y_true), len(y_true))
    kept = [y for y, p in zip(y_true, y_pred) if p == 1]
    after = _safe_div(sum(kept), len(kept)) if kept else 0.0
    enrichment = _safe_div(after, before) if before else math.nan

    auroc, auprc = _ranking_metrics(y_true, scores)
    return {
        "prefix_length": prefix,
        "n": len(rows),
        "positives": sum(y_true),
        "negatives": len(y_true) - sum(y_true),
        "auroc": auroc,
        "auprc": auprc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "mcc": mcc,
        "balanced_accuracy": balanced_accuracy,
        "viral_recall": sensitivity,
        "background_rejection": specificity,
        "enrichment_factor": enrichment,
        "false_rejection_rate_for_viral_reads": fnr,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def apply_threshold(row: dict[str, Any], threshold: dict[str, float]) -> int:
    return int(_passes(row, threshold))


def _passes(row: dict[str, Any], threshold: dict[str, float]) -> bool:
    return (
        int(float(row.get("mapq", 0))) >= int(threshold["mapq"])
        and float(row.get("aligned_fraction", 0.0)) >= float(threshold["min_aligned_fraction"])
        and float(row.get("identity", 0.0)) >= float(threshold["min_identity"])
    )


def _safe_div(num: float, den: float) -> float:
    if den == 0:
        return 0.0
    return num / den


def _mcc(tp: int, tn: int, fp: int, fn: int) -> float:
    den = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if den == 0:
        return 0.0
    return ((tp * tn) - (fp * fn)) / math.sqrt(den)


def _ranking_metrics(y_true: list[int], scores: list[float]) -> tuple[float, float]:
    if len(set(y_true)) < 2:
        return math.nan, math.nan
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score

        return float(roc_auc_score(y_true, scores)), float(average_precision_score(y_true, scores))
    except Exception:
        return _auroc_from_ranks(y_true, scores), _average_precision(y_true, scores)


def _auroc_from_ranks(y_true: list[int], scores: list[float]) -> float:
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return math.nan

    sorted_pairs = sorted(zip(scores, y_true), key=lambda item: item[0])
    rank_sum_pos = 0.0
    index = 0
    while index < len(sorted_pairs):
        j = index + 1
        while j < len(sorted_pairs) and sorted_pairs[j][0] == sorted_pairs[index][0]:
            j += 1
        average_rank = (index + 1 + j) / 2.0
        positives_in_tie = sum(label for _, label in sorted_pairs[index:j])
        rank_sum_pos += positives_in_tie * average_rank
        index = j

    return (rank_sum_pos - (n_pos * (n_pos + 1) / 2.0)) / (n_pos * n_neg)


def _average_precision(y_true: list[int], scores: list[float]) -> float:
    n_pos = sum(y_true)
    if n_pos == 0:
        return math.nan

    sorted_pairs = sorted(zip(scores, y_true), key=lambda item: item[0], reverse=True)
    tp = 0
    fp = 0
    previous_recall = 0.0
    average_precision = 0.0
    index = 0
    while index < len(sorted_pairs):
        j = index + 1
        while j < len(sorted_pairs) and sorted_pairs[j][0] == sorted_pairs[index][0]:
            j += 1
        group_pos = sum(label for _, label in sorted_pairs[index:j])
        group_total = j - index
        tp += group_pos
        fp += group_total - group_pos
        recall = tp / n_pos
        precision = tp / (tp + fp)
        average_precision += (recall - previous_recall) * precision
        previous_recall = recall
        index = j

    return average_precision
