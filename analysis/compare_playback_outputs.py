#!/usr/bin/env python3
"""Compare two or more corrected-AEF playback analysis output folders.

Each --analysis argument has the form LABEL=OUTPUT_DIR. The script discovers
barcode/target AEF and viral-coverage tables produced by the minimap-only and
ViroCatch corrected-AEF analysis scripts.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRIC_COLUMNS = ["Precision", "Recall", "Specificity", "F1-score", "Accuracy"]
TITLE_FONTSIZE = 15
AXIS_LABEL_FONTSIZE = 13
TICK_LABEL_FONTSIZE = 11
LEGEND_FONTSIZE = 11


@dataclass(frozen=True)
class Analysis:
    label: str
    root: Path
    column_title: str


@dataclass(frozen=True)
class TargetTables:
    barcode: str
    target: str
    aef_csv: Path
    coverage_csv: Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate combined AEF, viral-coverage, metric, and side-by-side "
            "diagnostic comparisons from two or more corrected-AEF outputs."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  compare_playback_outputs.py \\
    --analysis "Minimap-only=/path/to/minimap_analysis_output" \\
    --analysis "ViroCatch=/path/to/virocatch_analysis_output" \\
    --column-title "Minimap-only=Minimap-only AEF — index includes targets" \\
    --column-title "ViroCatch=ViroCatch AEF — index + model include targets" \\
    --output-dir /path/to/comparison_output

Add another repeatable --analysis argument for a third workflow. If its table
heading should differ from its plot legend, add the matching --column-title.
""",
    )
    parser.add_argument(
        "--analysis",
        action="append",
        required=True,
        metavar="LABEL=OUTPUT_DIR",
        help="Repeat at least twice. LABEL must be unique.",
    )
    parser.add_argument(
        "--column-title",
        action="append",
        default=[],
        metavar="LABEL=TABLE_HEADING",
        help="Optional exact summary-table AEF heading for an analysis label.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=None,
        help=(
            "Optional spike-in metadata CSV. The header row containing 'Sample name' "
            "is detected automatically. Omit it to leave sample-mixture labels blank."
        ),
    )
    parser.add_argument(
        "--no-side-by-side",
        action="store_true",
        help="Do not create panels from the diagnostic PNGs shared by analyses.",
    )
    parser.add_argument(
        "--image-dpi",
        type=int,
        default=180,
        help="Output resolution for generated plots (default: 180).",
    )
    return parser


def parse_key_value(value: str, option: str) -> tuple[str, str]:
    key, separator, item = value.partition("=")
    key = key.strip()
    item = item.strip()
    if not separator or not key or not item:
        raise ValueError(f"{option} must have the form LABEL=VALUE: {value!r}")
    return key, item


def parse_analyses(
    analysis_specs: list[str], column_specs: list[str]
) -> list[Analysis]:
    if len(analysis_specs) < 2:
        raise ValueError("At least two --analysis arguments are required")

    column_titles: dict[str, str] = {}
    for spec in column_specs:
        label, title = parse_key_value(spec, "--column-title")
        if label in column_titles:
            raise ValueError(f"Duplicate --column-title label: {label}")
        column_titles[label] = title

    analyses: list[Analysis] = []
    seen: set[str] = set()
    for spec in analysis_specs:
        label, raw_path = parse_key_value(spec, "--analysis")
        if label in seen:
            raise ValueError(f"Duplicate --analysis label: {label}")
        seen.add(label)
        root = Path(raw_path).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Analysis folder does not exist: {root}")
        if not (root / "tables").is_dir():
            raise FileNotFoundError(f"Analysis folder has no tables/ directory: {root}")
        analyses.append(
            Analysis(
                label=label,
                root=root,
                column_title=column_titles.get(label, f"{label} AEF"),
            )
        )

    unused = sorted(set(column_titles) - seen)
    if unused:
        raise ValueError(f"--column-title label(s) have no matching analysis: {unused}")
    return analyses


def natural_barcode_key(barcode: str) -> tuple[int, str]:
    match = re.search(r"(\d+)$", barcode)
    return (int(match.group(1)) if match else math.inf, barcode)


def discover_target_tables(analysis: Analysis) -> dict[tuple[str, str], TargetTables]:
    discovered: dict[tuple[str, str], TargetTables] = {}
    pattern = "barcode*/*/absolute_enrichment_factor_*.csv"
    for aef_csv in sorted((analysis.root / "tables").glob(pattern)):
        target_dir = aef_csv.parent
        barcode = target_dir.parent.name
        target = target_dir.name
        coverage_csv = target_dir / f"viral_base_coverage_table_{target}.csv"
        if not coverage_csv.is_file():
            raise FileNotFoundError(
                f"Missing coverage table corresponding to {aef_csv}: {coverage_csv}"
            )
        key = (barcode, target)
        if key in discovered:
            raise ValueError(f"Duplicate barcode/target tables in {analysis.root}: {key}")
        discovered[key] = TargetTables(
            barcode=barcode,
            target=target,
            aef_csv=aef_csv,
            coverage_csv=coverage_csv,
        )
    if not discovered:
        raise FileNotFoundError(
            f"No barcode/target AEF tables were found below {analysis.root / 'tables'}"
        )
    return discovered


def find_metadata_header(path: Path) -> int:
    with path.open(encoding="utf-8-sig", errors="replace") as handle:
        for index, line in enumerate(handle):
            if "Sample name" in line:
                return index
    raise ValueError(f"Could not find a metadata header containing 'Sample name': {path}")


def format_sample_mixture(sample: object) -> str:
    if pd.isna(sample):
        return ""
    text = str(sample).strip()
    if not text:
        return ""
    parts = [part.strip() for part in text.split("+")]
    if len(parts) > 1:
        formatted = f"{parts[0]} + {' + '.join(parts[1:])}"
    else:
        formatted = text
    if any(token in formatted.upper() for token in ("TEV_", "TRV_")):
        formatted += " spike-in"
    return formatted


def load_sample_mixtures(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    if not path.is_file():
        raise FileNotFoundError(f"Metadata CSV does not exist: {path}")
    metadata = pd.read_csv(path, skiprows=find_metadata_header(path))
    if "Sample name" not in metadata:
        raise ValueError(f"Metadata has no 'Sample name' column: {path}")
    bc_columns = [column for column in metadata.columns if str(column).startswith("BC")]
    if not bc_columns:
        raise ValueError(f"Metadata has no BC column: {path}")

    # The rightmost BC column is the most recent sequencing run in this metadata.
    bc_column = bc_columns[-1]
    result: dict[str, str] = {}
    for _, row in metadata.iterrows():
        bc = pd.to_numeric(row[bc_column], errors="coerce")
        if pd.isna(bc):
            continue
        barcode = f"barcode{int(bc):02d}"
        result[barcode] = format_sample_mixture(row["Sample name"])
    return result


def valid_aef_rows(table: pd.DataFrame) -> pd.DataFrame:
    required = {"time_bin_min", "AEF"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"AEF table is missing columns: {sorted(missing)}")
    valid = table.dropna(subset=["time_bin_min", "AEF"]).copy()
    if "control_used_pseudocount" in valid:
        valid = valid[valid["control_used_pseudocount"].eq(0)].copy()
    return valid.sort_values("time_bin_min")


def save_figure(path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()


def plot_combined_aef(
    key: tuple[str, str],
    analyses: list[Analysis],
    tables_by_analysis: dict[str, dict[tuple[str, str], TargetTables]],
    output_path: Path,
    dpi: int,
) -> dict[str, float]:
    barcode, target = key
    plt.figure(figsize=(11, 5.5))
    final_values: dict[str, float] = {}
    colors = plt.get_cmap("tab10").colors

    for index, analysis in enumerate(analyses):
        target_tables = tables_by_analysis[analysis.label].get(key)
        if target_tables is None:
            continue
        valid = valid_aef_rows(pd.read_csv(target_tables.aef_csv))
        if valid.empty:
            continue
        color = colors[index % len(colors)]
        final_aef = float(valid.iloc[-1]["AEF"])
        final_values[analysis.label] = final_aef
        plt.plot(
            valid["time_bin_min"],
            valid["AEF"],
            color=color,
            linewidth=1.8,
            label=f"{analysis.label} (final AEF: {final_aef:.2f})",
        )
        plt.scatter(
            [valid.iloc[-1]["time_bin_min"]],
            [final_aef],
            color=color,
            s=25,
            zorder=5,
        )

    plt.axhline(1.0, color="grey", linestyle="--", linewidth=1)
    plt.title(
        f"AEF Comparison\nBarcode: {barcode} | Target species: {target}",
        fontsize=TITLE_FONTSIZE,
        pad=8,
    )
    plt.xlabel("Experiment time (min)", fontsize=AXIS_LABEL_FONTSIZE)
    plt.ylabel("AEF", fontsize=AXIS_LABEL_FONTSIZE)
    plt.xticks(fontsize=TICK_LABEL_FONTSIZE)
    plt.yticks(fontsize=TICK_LABEL_FONTSIZE)
    plt.gca().set_axisbelow(True)
    plt.grid(True, alpha=0.25, linewidth=0.8)
    handles, labels = plt.gca().get_legend_handles_labels()
    if handles:
        plt.legend(handles, labels, fontsize=LEGEND_FONTSIZE)
    save_figure(output_path, dpi)
    return final_values


def detect_adaptive_condition(
    coverage: pd.DataFrame, analysis: Analysis
) -> str | None:
    conditions = [
        str(value)
        for value in coverage["adaptive_or_control"].dropna().unique()
        if str(value) != "control"
    ]
    if len(conditions) > 1:
        raise ValueError(
            f"Coverage table for {analysis.label} has multiple adaptive labels: {conditions}"
        )
    return conditions[0] if conditions else None


def plot_combined_coverage(
    key: tuple[str, str],
    analyses: list[Analysis],
    tables_by_analysis: dict[str, dict[tuple[str, str], TargetTables]],
    output_path: Path,
    dpi: int,
) -> None:
    barcode, target = key
    plt.figure(figsize=(11, 5.5))
    colors = plt.get_cmap("tab10").colors
    plotted = 0
    control_series: list[tuple[Analysis, pd.DataFrame, str]] = []
    for index, analysis in enumerate(analyses):
        target_tables = tables_by_analysis[analysis.label].get(key)
        if target_tables is None:
            continue
        coverage = pd.read_csv(target_tables.coverage_csv)
        required = {
            "adaptive_or_control",
            "time_bin_min",
            "depth_equivalent_coverage",
        }
        missing = required - set(coverage.columns)
        if missing:
            raise ValueError(
                f"Coverage table is missing columns {sorted(missing)}: "
                f"{target_tables.coverage_csv}"
            )
        adaptive = detect_adaptive_condition(coverage, analysis)
        color = colors[index % len(colors)]
        if adaptive is not None:
            group = coverage[coverage["adaptive_or_control"].eq(adaptive)].sort_values(
                "time_bin_min"
            )
            if not group.empty:
                plt.plot(
                    group["time_bin_min"],
                    group["depth_equivalent_coverage"],
                    color=color,
                    linestyle="-",
                    linewidth=1.8,
                    label=f"{analysis.label} adaptive",
                )
                plotted += 1
        control = coverage[coverage["adaptive_or_control"].eq("control")].sort_values(
            "time_bin_min"
        )
        if not control.empty:
            control_series.append((analysis, control, color))

    if control_series:
        first_control = control_series[0][1]
        controls_are_common = all(
            coverage_series_equal(first_control, control)
            for _, control, _ in control_series[1:]
        )
        if controls_are_common:
            plt.plot(
                first_control["time_bin_min"],
                first_control["depth_equivalent_coverage"],
                color="grey",
                linestyle="--",
                linewidth=1.8,
                label="Common control",
            )
            plotted += 1
        else:
            for analysis, control, color in control_series:
                plt.plot(
                    control["time_bin_min"],
                    control["depth_equivalent_coverage"],
                    color=color,
                    linestyle="--",
                    linewidth=1.8,
                    label=f"{analysis.label} control",
                )
                plotted += 1

    if not plotted:
        plt.text(0.5, 0.5, "No comparable viral coverage data", ha="center", va="center")
    plt.title(
        f"Depth-Equivalent Viral Coverage Comparison\n"
        f"Barcode: {barcode} | Target species: {target}",
        fontsize=TITLE_FONTSIZE,
        pad=8,
    )
    plt.xlabel("Experiment time (min)", fontsize=AXIS_LABEL_FONTSIZE)
    plt.ylabel("Viral coverage", fontsize=AXIS_LABEL_FONTSIZE)
    plt.xticks(fontsize=TICK_LABEL_FONTSIZE)
    plt.yticks(fontsize=TICK_LABEL_FONTSIZE)
    plt.gca().set_axisbelow(True)
    plt.grid(True, alpha=0.25, linewidth=0.8)
    plt.legend(fontsize=LEGEND_FONTSIZE)
    save_figure(output_path, dpi)


def coverage_series_equal(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    columns = ["time_bin_min", "depth_equivalent_coverage"]
    left_values = left[columns].reset_index(drop=True)
    right_values = right[columns].reset_index(drop=True)
    if left_values.shape != right_values.shape:
        return False
    return bool(
        np.allclose(
            left_values.to_numpy(dtype=float),
            right_values.to_numpy(dtype=float),
            equal_nan=True,
        )
    )


def primary_metric_row(path: Path) -> pd.Series | None:
    if not path.is_file():
        return None
    table = pd.read_csv(path)
    if table.empty:
        return None
    return table.iloc[0]


def plot_metric_comparison(
    barcode: str,
    analyses: list[Analysis],
    filename: str,
    title: str,
    output_path: Path,
    dpi: int,
) -> None:
    rows: list[tuple[str, pd.Series]] = []
    for analysis in analyses:
        path = analysis.root / "tables" / barcode / filename
        row = primary_metric_row(path)
        if row is not None:
            rows.append((analysis.label, row))
    if not rows:
        return

    x = np.arange(len(METRIC_COLUMNS))
    width = min(0.8 / len(rows), 0.35)
    colors = plt.get_cmap("tab10").colors
    plt.figure(figsize=(11, 5.5))
    offsets = (np.arange(len(rows)) - (len(rows) - 1) / 2) * width
    for index, ((label, row), offset) in enumerate(zip(rows, offsets)):
        values = [pd.to_numeric(row.get(metric), errors="coerce") for metric in METRIC_COLUMNS]
        bars = plt.bar(
            x + offset,
            values,
            width=width,
            color=colors[index % len(colors)],
            label=label,
        )
        for bar, value in zip(bars, values):
            if pd.isna(value):
                continue
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                float(value) + 0.015,
                f"{float(value) * 100:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                rotation=0,
            )
    plt.xticks(x, METRIC_COLUMNS)
    plt.ylim(0, 1.14)
    plt.ylabel("Metric value", fontsize=AXIS_LABEL_FONTSIZE)
    plt.title(f"{title}\nBarcode: {barcode}", fontsize=TITLE_FONTSIZE, pad=8)
    plt.xticks(fontsize=TICK_LABEL_FONTSIZE)
    plt.yticks(fontsize=TICK_LABEL_FONTSIZE)
    plt.legend(
        fontsize=LEGEND_FONTSIZE,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0,
    )
    plt.grid(axis="y", alpha=0.25)
    save_figure(output_path, dpi)


def common_diagnostic_pngs(
    barcode: str, analyses: list[Analysis]
) -> list[str]:
    sets: list[set[str]] = []
    for analysis in analyses:
        plot_dir = analysis.root / "plots" / barcode
        if not plot_dir.is_dir():
            return []
        sets.append({path.name for path in plot_dir.glob("*.png")})
    if not sets:
        return []
    return sorted(set.intersection(*sets) - {"read_length_distribution.png"})


def crop_outer_whitespace(image: np.ndarray) -> np.ndarray:
    """Trim only the outer near-white margin of an already-rendered plot."""
    rgb = image[..., :3]
    nonwhite = np.any(rgb < 0.985, axis=2)
    rows, columns = np.where(nonwhite)
    if not len(rows):
        return image
    padding = 8
    row_start = max(int(rows.min()) - padding, 0)
    row_end = min(int(rows.max()) + padding + 1, image.shape[0])
    column_start = max(int(columns.min()) - padding, 0)
    column_end = min(int(columns.max()) + padding + 1, image.shape[1])
    return image[row_start:row_end, column_start:column_end]


def make_side_by_side_panel(
    barcode: str,
    filename: str,
    analyses: list[Analysis],
    output_path: Path,
    dpi: int,
) -> None:
    images = [
        crop_outer_whitespace(
            plt.imread(analysis.root / "plots" / barcode / filename)
        )
        for analysis in analyses
    ]
    panel_width = 6.5
    image_heights = [
        panel_width / (image.shape[1] / image.shape[0]) for image in images
    ]
    figure_height = max(image_heights) + 0.65
    figure, axes = plt.subplots(
        1,
        len(analyses),
        figsize=(panel_width * len(analyses), figure_height),
        squeeze=False,
        constrained_layout=True,
    )
    for axis, analysis, image in zip(axes[0], analyses, images):
        axis.imshow(image)
        axis.set_title(analysis.label, fontsize=TITLE_FONTSIZE, pad=4)
        axis.axis("off")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def find_truth_cache(analysis: Analysis) -> Path:
    manifest_path = analysis.root / "analysis_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        raw_cache = manifest.get("truth_cache")
        if raw_cache and Path(raw_cache).is_file():
            return Path(raw_cache)
    candidates = sorted((analysis.root / "tables").glob("*_merged_posthoc_truth.csv"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Could not uniquely identify a merged post-hoc truth table in "
            f"{analysis.root / 'tables'}"
        )
    return candidates[0]


def load_read_lengths(
    analysis: Analysis, barcodes: set[str]
) -> dict[str, pd.DataFrame]:
    cache = find_truth_cache(analysis)
    required = [
        "read_id",
        "barcode_arrangement",
        "analysis_condition",
        "sequence_length_template",
    ]
    parts: dict[str, list[pd.DataFrame]] = {barcode: [] for barcode in barcodes}
    for chunk in pd.read_csv(cache, usecols=required, chunksize=100_000):
        selected = chunk[
            chunk["barcode_arrangement"].isin(barcodes)
            & chunk["analysis_condition"].notna()
            & chunk["sequence_length_template"].gt(0)
        ][required]
        if selected.empty:
            continue
        for barcode, group in selected.groupby("barcode_arrangement", sort=False):
            parts[str(barcode)].append(group.copy())
    return {
        barcode: (
            pd.concat(groups, ignore_index=True).drop_duplicates(
                subset="read_id", keep="first"
            )
            if groups
            else pd.DataFrame(columns=required)
        )
        for barcode, groups in parts.items()
    }


def plot_read_length_comparison(
    barcode: str,
    analyses: list[Analysis],
    read_lengths: dict[str, dict[str, pd.DataFrame]],
    output_path: Path,
    dpi: int,
) -> None:
    available = [
        read_lengths[analysis.label][barcode]
        for analysis in analyses
        if not read_lengths[analysis.label][barcode].empty
    ]
    if not available:
        return
    all_lengths = pd.concat(
        [table["sequence_length_template"] for table in available],
        ignore_index=True,
    )
    upper = max(float(all_lengths.quantile(0.995)), 1.0)
    bins = np.linspace(0, upper, 121)

    figure, axes = plt.subplots(
        1,
        len(analyses),
        figsize=(7 * len(analyses), 5.5),
        sharex=True,
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )
    for axis, analysis in zip(axes[0], analyses):
        table = read_lengths[analysis.label][barcode]
        conditions = [
            str(value)
            for value in table["analysis_condition"].dropna().unique()
            if str(value) != "control"
        ]
        adaptive_condition = conditions[0] if conditions else None
        for condition, label, color in (
            (adaptive_condition, "Adaptive", "#1f77b4"),
            ("control", "Control", "#ff7f0e"),
        ):
            if condition is None:
                continue
            values = table.loc[
                table["analysis_condition"].eq(condition),
                "sequence_length_template",
            ]
            if values.empty:
                continue
            axis.hist(
                values,
                bins=bins,
                histtype="stepfilled",
                alpha=0.25,
                linewidth=1.5,
                edgecolor=color,
                color=color,
                label=label,
            )
        axis.set_title(analysis.label, fontsize=TITLE_FONTSIZE, pad=6)
        axis.set_xlabel("Final read length (bp)", fontsize=AXIS_LABEL_FONTSIZE)
        axis.set_ylabel("Read count", fontsize=AXIS_LABEL_FONTSIZE)
        axis.tick_params(labelsize=TICK_LABEL_FONTSIZE)
        axis.legend(fontsize=LEGEND_FONTSIZE)
        axis.grid(alpha=0.25)
    figure.suptitle(
        f"Read Length Distribution Comparison — {barcode}",
        fontsize=TITLE_FONTSIZE,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def write_summary(
    keys: list[tuple[str, str]],
    analyses: list[Analysis],
    tables_by_analysis: dict[str, dict[tuple[str, str], TargetTables]],
    mixtures: dict[str, str],
    output_dir: Path,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for barcode, target in keys:
        row: dict[str, object] = {
            "barcode": barcode,
            "sample mixture": mixtures.get(barcode, ""),
            "target": target,
        }
        for analysis in analyses:
            target_tables = tables_by_analysis[analysis.label].get((barcode, target))
            if target_tables is None:
                row[analysis.column_title] = np.nan
                continue
            valid = valid_aef_rows(pd.read_csv(target_tables.aef_csv))
            row[analysis.column_title] = (
                float(valid.iloc[-1]["AEF"]) if not valid.empty else np.nan
            )
        rows.append(row)

    summary = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "aef_comparison_summary.csv", index=False)
    summary.to_csv(output_dir / "aef_comparison_summary.tsv", sep="\t", index=False)
    (output_dir / "aef_comparison_summary.md").write_text(
        dataframe_to_markdown(summary)
    )
    return summary


def dataframe_to_markdown(table: pd.DataFrame) -> str:
    """Render a small DataFrame without pandas' optional tabulate dependency."""

    def format_value(value: object) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            text = f"{float(value):.3f}"
        else:
            text = str(value)
        return text.replace("|", r"\|").replace("\n", " ")

    header = "| " + " | ".join(format_value(column) for column in table.columns) + " |"
    separator = "| " + " | ".join("---" for _ in table.columns) + " |"
    rows = [
        "| " + " | ".join(format_value(value) for value in row) + " |"
        for row in table.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows]) + "\n"


def main() -> None:
    args = build_parser().parse_args()
    if args.image_dpi <= 0:
        raise ValueError("--image-dpi must be greater than zero")
    analyses = parse_analyses(args.analysis, args.column_title)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    tables_by_analysis = {
        analysis.label: discover_target_tables(analysis) for analysis in analyses
    }
    keys = sorted(
        set().union(*(set(tables) for tables in tables_by_analysis.values())),
        key=lambda item: (natural_barcode_key(item[0]), item[1]),
    )
    barcodes = sorted({barcode for barcode, _ in keys}, key=natural_barcode_key)
    mixtures = load_sample_mixtures(args.metadata_csv)
    read_lengths: dict[str, dict[str, pd.DataFrame]] = {}
    if not args.no_side_by_side:
        barcode_set = set(barcodes)
        read_lengths = {
            analysis.label: load_read_lengths(analysis, barcode_set)
            for analysis in analyses
        }

    for key in keys:
        barcode, target = key
        target_plot_dir = output_dir / "plots" / barcode / target
        plot_combined_aef(
            key,
            analyses,
            tables_by_analysis,
            target_plot_dir / f"aef_comparison_{target}.png",
            args.image_dpi,
        )
        plot_combined_coverage(
            key,
            analyses,
            tables_by_analysis,
            target_plot_dir / f"viral_coverage_comparison_{target}.png",
            args.image_dpi,
        )

    for barcode in barcodes:
        barcode_plot_dir = output_dir / "plots" / barcode
        plot_metric_comparison(
            barcode,
            analyses,
            "classifier_last_call_metrics_viral_vs_nonviral.csv",
            "Classifier Performance Comparison",
            barcode_plot_dir / "classifier_performance_metrics_comparison.png",
            args.image_dpi,
        )
        plot_metric_comparison(
            barcode,
            analyses,
            "observed_outcome_metrics_viral_vs_nonviral.csv",
            "Observed Outcome Performance Comparison",
            barcode_plot_dir / "observed_outcome_metrics_comparison.png",
            args.image_dpi,
        )
        if not args.no_side_by_side:
            plot_read_length_comparison(
                barcode,
                analyses,
                read_lengths,
                barcode_plot_dir
                / "side_by_side"
                / "read_length_distribution.png",
                args.image_dpi,
            )
            for filename in common_diagnostic_pngs(barcode, analyses):
                make_side_by_side_panel(
                    barcode,
                    filename,
                    analyses,
                    barcode_plot_dir / "side_by_side" / filename,
                    args.image_dpi,
                )

    summary = write_summary(
        keys, analyses, tables_by_analysis, mixtures, output_dir / "tables"
    )
    manifest = {
        "analyses": [
            {
                "label": analysis.label,
                "input_dir": str(analysis.root),
                "summary_column": analysis.column_title,
            }
            for analysis in analyses
        ],
        "metadata_csv": str(args.metadata_csv) if args.metadata_csv else None,
        "output_dir": str(output_dir),
        "barcode_target_rows": len(summary),
        "barcodes": barcodes,
        "side_by_side_diagnostics": not args.no_side_by_side,
    }
    (output_dir / "comparison_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(f"Wrote {len(keys)} barcode/target comparisons to {output_dir}")
    print(f"Summary: {output_dir / 'tables' / 'aef_comparison_summary.csv'}")


if __name__ == "__main__":
    main()
