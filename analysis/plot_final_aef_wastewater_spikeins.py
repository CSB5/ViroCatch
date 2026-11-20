#!/usr/bin/env python3
"""Plot end-of-run AEF for externally specified wastewater spike-ins."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update(
    {
        "svg.fonttype": "none",
        "text.usetex": False,
    }
)
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from _cli import run_cli


CONTEXT_ORDER = ["genomes in", "genomes out"]
METHOD_ORDER = ["minimap2", "ViroCatch"]
COLORS = {"minimap2": "#1f77b4", "ViroCatch": "#2ca02c"}
OUTPUT_NAME = "final_aef_2h_wastewater_spikeins_minimap2_vs_virocatch"


def positive_duration(value: str) -> float:
    try:
        minutes = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Duration must be a positive finite number") from exc
    if not math.isfinite(minutes) or minutes <= 0:
        raise argparse.ArgumentTypeError("Duration must be a positive finite number")
    return minutes


def duration_tag(minutes: float) -> str:
    return f"{minutes / 60:g}h" if minutes % 60 == 0 else f"{minutes:g}min"


def output_name_for_duration(minutes: float) -> str:
    return f"final_aef_{duration_tag(minutes)}_wastewater_spikeins_minimap2_vs_virocatch"


def aef_value_column(minutes: float) -> str:
    # Preserve the existing manuscript CSV schema for the default 120-minute run.
    return "final_aef_2h" if minutes == 120 else "final_aef"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--metadata",
        type=Path,
        help=(
            "Optional local spreadsheet for sample-name/copy-count annotations "
            "and wastewater checks. Not needed for AEF values or figure labels; "
            "omit for public reproduction."
        ),
    )
    result.add_argument(
        "--sample-spec",
        type=Path,
        required=True,
        help=(
            "External CSV with barcode, plot_group, spike_in_level, and "
            "target_contains columns"
        ),
    )
    result.add_argument("--genomes-in", type=Path, required=True)
    result.add_argument("--genomes-out", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument(
        "--duration-minutes", type=positive_duration, default=120.0,
        help=(
            "Nominal duration of the supplied end-of-run comparison summaries "
            "(default: 120). Controls labels, filenames and exported duration metadata; "
            "does NOT truncate a longer run or extract a time point."
        ),
    )
    result.add_argument(
        "--allow-missing-aef",
        action="store_true",
        help=(
            "Show blank/NaN AEF as N/A without drawing a bar; export a blank "
            "value and an aef_status column. Zero remains 0.00. By default, "
            "unavailable AEF is an error. Does not change AEF calculations."
        ),
    )
    result.add_argument(
        "--compact-panel",
        action="store_true",
        help=(
            "Generate the compact 5.63 x 2.89 inch final comparison plot with "
            "editable SVG text, virus labels, and AEF values above every bar"
        ),
    )
    return result


def read_sample_specs(
    path: Path,
) -> tuple[dict[str, dict[str, str]], list[str], list[str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"barcode", "plot_group", "spike_in_level", "target_contains"}
        missing_columns = required - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(
                f"{path} is missing sample-spec columns: "
                + ", ".join(sorted(missing_columns))
            )
        rows = list(reader)

    specs: dict[str, dict[str, str]] = {}
    group_order: list[str] = []
    level_order: list[str] = []
    for row in rows:
        barcode = row["barcode"].strip()
        group = row["plot_group"].strip()
        level = row["spike_in_level"].strip()
        target_contains = row["target_contains"].strip()
        if not all((barcode, group, level, target_contains)):
            raise ValueError(f"Blank required value in sample spec {path}: {row}")
        if barcode in specs:
            raise ValueError(f"Duplicate barcode in sample spec {path}: {barcode}")
        specs[barcode] = {
            "plot_group": group,
            "spike_in_level": level,
            "target_contains": target_contains,
        }
        if group not in group_order:
            group_order.append(group)
        if level not in level_order:
            level_order.append(level)
    if not specs:
        raise ValueError(f"Sample spec contains no rows: {path}")
    return specs, group_order, level_order


def read_metadata(
    path: Path, sample_specs: dict[str, dict[str, str]]
) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))

    try:
        header_index = next(
            index for index, row in enumerate(rows) if row and row[0] == "Sample name"
        )
    except StopIteration as exc:
        raise ValueError(f"No 'Sample name' header row found in {path}") from exc

    header = rows[header_index]
    bc_columns = [index for index, value in enumerate(header) if value == "BC"]
    if not bc_columns:
        raise ValueError(f"No 'BC' column found in {path}")
    bc_index = max(bc_columns)
    sample_index = header.index("Sample name")
    description_index = header.index("Description")
    amount_index = header.index("Spike-in amt")

    selected: dict[str, dict[str, str]] = {}
    for row in rows[header_index + 1 :]:
        if len(row) <= bc_index or not row[bc_index].strip().isdigit():
            continue
        barcode = f"barcode{int(row[bc_index])}"
        if barcode not in sample_specs:
            continue
        description = row[description_index].strip()
        if "sewage" not in description.lower() and "wastewater" not in description.lower():
            raise ValueError(
                f"{barcode} is not labelled as a sewage/wastewater mixture: {description!r}"
            )
        selected[barcode] = {
            "sample_name": row[sample_index].strip(),
            "description": description,
            "spike_in_copies": row[amount_index].strip(),
        }

    missing = sorted(set(sample_specs) - set(selected))
    if missing:
        raise ValueError(
            "Metadata is missing expected wastewater spike-ins: "
            + ", ".join(missing)
        )
    return selected


def read_comparison(
    path: Path,
    context: str,
    metadata: dict[str, dict[str, str]] | None,
    sample_specs: dict[str, dict[str, str]],
    duration_minutes: float = 120.0,
    allow_missing_aef: bool = False,
) -> list[dict[str, str | float]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"No header found in {path}")
        minimap_column = next(
            (name for name in reader.fieldnames if name.startswith("Minimap-only AEF")),
            None,
        )
        virocatch_column = next(
            (name for name in reader.fieldnames if name.startswith("ViroCatch AEF")),
            None,
        )
        if minimap_column is None or virocatch_column is None:
            raise ValueError(
                f"Expected Minimap-only and ViroCatch AEF columns in {path}"
            )
        source_rows = {
            row["barcode"]: row
            for row in reader
            if row.get("barcode") in sample_specs
        }

    missing = sorted(set(sample_specs) - set(source_rows))
    if missing:
        raise ValueError(f"{path} is missing expected barcodes: {', '.join(missing)}")

    output: list[dict[str, str | float]] = []
    for barcode, spec in sample_specs.items():
        source = source_rows[barcode]
        target = source["target"]
        target_contains = spec["target_contains"]
        if target_contains.lower() not in target.lower():
            raise ValueError(f"Target mismatch for {barcode}: {target!r}")
        # The public sample spec supplies figure labels and target validation.
        # Private spreadsheet annotations never determine AEF values or bars.
        meta = metadata[barcode] if metadata is not None else {}
        for method, column in (
            ("minimap2", minimap_column),
            ("ViroCatch", virocatch_column),
        ):
            raw = source[column]
            if raw is None:
                raise ValueError(f"Missing CSV field for {barcode}, {context}, {method} in {path}")
            try:
                value = float(raw) if raw.strip() else math.nan
            except ValueError as exc:
                raise ValueError(
                    f"Invalid AEF {raw!r} for {barcode}, {context}, {method} in {path}"
                ) from exc
            if math.isinf(value):
                raise ValueError(
                    f"Infinite AEF for {barcode}, {context}, {method} in {path}; "
                    "inspect the source analysis."
                )
            if math.isnan(value) and not allow_missing_aef:
                raise ValueError(
                    f"AEF is unavailable for {barcode}, {context}, {method}. "
                    "Inspect adaptive/control read counts and pseudocount flags; "
                    "a short validation run may need more data. "
                    "Use --allow-missing-aef to explicitly mark unavailable values as N/A."
                )
            output.append(
                {
                    "plot_group": spec["plot_group"],
                    "genome_context": context,
                    "spike_in_level": spec["spike_in_level"],
                    "spike_in_copies": meta.get("spike_in_copies", ""),
                    "barcode": barcode,
                    "sample_name": meta.get("sample_name", ""),
                    "target": target,
                    "method": method,
                    aef_value_column(duration_minutes): value,
                    "source_csv": str(path.resolve()),
                }
            )
            if duration_minutes != 120:
                output[-1]["duration_minutes"] = duration_minutes
            if allow_missing_aef:
                output[-1]["aef_status"] = "unavailable" if math.isnan(value) else "available"
    return output


def sort_rows(
    rows: list[dict[str, str | float]],
    group_order: list[str],
    level_order: list[str],
) -> None:
    rows.sort(
        key=lambda row: (
            group_order.index(str(row["plot_group"])),
            CONTEXT_ORDER.index(str(row["genome_context"])),
            level_order.index(str(row["spike_in_level"])),
            METHOD_ORDER.index(str(row["method"])),
        )
    )


def write_plot_data(
    rows: list[dict[str, str | float]], output: Path, duration_minutes: float = 120.0,
) -> None:
    fields = [
        "plot_group",
        "genome_context",
        "spike_in_level",
        "spike_in_copies",
        "barcode",
        "sample_name",
        "target",
        "method",
        aef_value_column(duration_minutes),
        "source_csv",
    ]
    if duration_minutes != 120:
        fields.insert(fields.index("final_aef"), "duration_minutes")
    if any("aef_status" in row for row in rows):
        fields.append("aef_status")
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            exported = dict(row)
            value_column = aef_value_column(duration_minutes)
            if math.isnan(float(row[value_column])):
                exported[value_column] = ""
            writer.writerow(exported)


def draw_plot(
    rows: list[dict[str, str | float]],
    output_stem: Path,
    group_order: list[str],
    level_order: list[str],
    *,
    compact_panel: bool = False,
    duration_minutes: float = 120.0,
) -> None:
    value_column = aef_value_column(duration_minutes)
    tag = duration_tag(duration_minutes)
    values = {
        (
            str(row["plot_group"]),
            str(row["genome_context"]),
            str(row["spike_in_level"]),
            str(row["method"]),
        ): float(row[value_column])
        for row in rows
    }
    has_missing = any(math.isnan(value) for value in values.values())

    fig, ax = plt.subplots(
        figsize=(5.63, 2.89) if compact_panel else (14.5, 6.4)
    )
    bar_width = 0.34
    level_step = 0.88
    context_gap = 0.55 if compact_panel else 0.72
    group_gap = 0.70 if compact_panel else 1.12
    tick_positions: list[float] = []
    tick_labels: list[str] = []
    context_spans: list[tuple[str, float, float]] = []
    group_spans: list[tuple[str, float, float]] = []
    cursor = 0.0

    for group_index, group in enumerate(group_order):
        group_start = cursor
        group_levels = [
            level
            for level in level_order
            if any(
                str(row["plot_group"]) == group
                and str(row["spike_in_level"]) == level
                for row in rows
            )
        ]
        for context_index, context in enumerate(CONTEXT_ORDER):
            context_start = cursor
            for level in group_levels:
                center = cursor
                tick_positions.append(center)
                tick_labels.append(f"{level}%")
                for method_index, method in enumerate(METHOD_ORDER):
                    x_value = center + (method_index - 0.5) * bar_width
                    value = values[(group, context, level, method)]
                    if math.isnan(value):
                        ax.annotate(
                            "N/A", (x_value, 0),
                            xytext=(0, 2 if compact_panel else 4),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=4 if compact_panel else 9,
                            annotation_clip=False,
                        )
                        continue
                    ax.bar(
                        x_value,
                        value,
                        width=bar_width,
                        color=COLORS[method],
                        alpha=0.88 if compact_panel else 1.0,
                        label=(
                            method
                            if group_index == 0
                            and context_index == 0
                            and level == group_levels[0]
                            else None
                        ),
                        zorder=3,
                    )
                    ax.annotate(
                        f"{value:.2f}",
                        (x_value, value),
                        xytext=(0, 2 if compact_panel else 4),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=4 if compact_panel else 9,
                        annotation_clip=False,
                    )
                cursor += level_step
            context_end = cursor - level_step
            context_spans.append((context, context_start, context_end))
            if context_index < len(CONTEXT_ORDER) - 1:
                cursor += context_gap
        group_end = cursor - level_step
        group_spans.append((group, group_start, group_end))
        if group_index < len(group_order) - 1:
            cursor += group_gap

    max_value = max((value for value in values.values() if math.isfinite(value)), default=0)
    ax.set_ylim(0, max_value * 1.17 if max_value > 0 else 1.17)
    legend_options = {}
    if has_missing:
        # Reserve missing edge positions and retain both legend entries even
        # when a method has no finite values (no fake zero-height bars).
        left = tick_positions[0] - bar_width
        right = tick_positions[-1] + bar_width
        padding = (right - left) * 0.05
        ax.set_xlim(left - padding, right + padding)
        legend_options["handles"] = [
            Patch(facecolor=COLORS[method], alpha=0.88 if compact_panel else 1.0, label=method)
            for method in METHOD_ORDER
        ]
        fig.text(
            0.075 if compact_panel else 0.08, 0.02,
            "N/A: AEF unavailable (not zero).",
            fontsize=5 if compact_panel else 9, color="0.4",
        )
    if not compact_panel:
        ax.set_ylabel(f"Final AEF ({tag})", fontsize=16, fontweight="bold")
    elif duration_minutes != 120:
        ax.set_title(f"Final AEF ({tag})", fontsize=7, pad=10, loc="left")
    ax.set_xticks(tick_positions, tick_labels)
    if compact_panel:
        ax.tick_params(axis="x", labelsize=6, width=0.7, length=2.5, pad=2)
        ax.tick_params(axis="y", labelsize=6, width=0.7, length=2.5, pad=2)
        ax.grid(
            True,
            axis="y",
            color="#b0b0b0",
            linewidth=0.5,
            alpha=0.30,
            zorder=0,
        )
    else:
        ax.tick_params(axis="x", labelsize=12)
        ax.tick_params(axis="y", labelsize=13)
        ax.grid(True, axis="y", alpha=0.25, zorder=0)
    ax.axhline(1.0, color="0.45", linestyle="--", linewidth=1.1, zorder=1)
    if compact_panel:
        group_divider = (group_spans[0][2] + group_spans[1][1]) / 2
        ax.axvline(
            group_divider,
            color="0.55",
            linestyle="--",
            linewidth=1.0,
            zorder=2,
        )
        ax.spines["top"].set_visible(False)
        short_legend = (
            {"bbox_to_anchor": (1.0, 1.16), "ncol": 2}
            if duration_minutes != 120 else {}
        )
        legend = ax.legend(
            loc="upper right",
            fontsize=6.8,
            frameon=True,
            framealpha=1.0,
            facecolor="white",
            edgecolor="#bfbfbf",
            borderpad=0.5,
            labelspacing=0.4,
            handlelength=1.8,
            handletextpad=0.6,
            **short_legend,
            **legend_options,
        )
        legend.get_frame().set_linewidth(0.6)
    else:
        duration_description = (
            f"{duration_minutes / 60:g}-hour" if duration_minutes % 60 == 0
            else f"{duration_minutes:g}-minute"
        )
        ax.set_title(
            f"Final AEF after {duration_description} wastewater spike-in playback",
            fontsize=18,
            pad=15,
        )
        ax.legend(
            loc="upper right",
            frameon=True,
            facecolor="white",
            framealpha=1.0,
            fontsize=14,
            **legend_options,
        )

    axis_transform = ax.get_xaxis_transform()
    spike_y = -0.050 if compact_panel else -0.055
    context_line_y = -0.070 if compact_panel else -0.075
    context_text_y = -0.100 if compact_panel else -0.115
    group_line_y = -0.145 if compact_panel else -0.175
    group_text_y = -0.175 if compact_panel else -0.215
    spike_caption = ax.text(
        -0.075,
        spike_y,
        "Spike-in level:",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=6 if compact_panel else 11,
        color="0.45",
        clip_on=False,
    )
    context_artists = []
    group_artists = []
    for context, start, end in context_spans:
        line = ax.plot(
            [start - 0.34, end + 0.34],
            [context_line_y, context_line_y],
            transform=axis_transform,
            color="black",
            linewidth=0.6 if compact_panel else 1.2,
            clip_on=False,
        )[0]
        label = ax.text(
            (start + end) / 2,
            context_text_y,
            context,
            transform=axis_transform,
            ha="center",
            va="top",
            fontsize=6.5 if compact_panel else 14,
        )
        context_artists.append((line, label))
    for group, start, end in group_spans:
        line = ax.plot(
            [start - 0.34, end + 0.34],
            [group_line_y, group_line_y],
            transform=axis_transform,
            color="black",
            linewidth=0.7 if compact_panel else 1.4,
            clip_on=False,
        )[0]
        label = ax.text(
            (start + end) / 2,
            group_text_y,
            group,
            transform=axis_transform,
            ha="center",
            va="top",
            fontsize=8 if compact_panel else 17,
            fontweight="bold",
        )
        group_artists.append((line, label))

    if compact_panel:
        fig.subplots_adjust(
            left=0.075, right=0.99,
            top=0.96 if duration_minutes == 120 else 0.88, bottom=0.31,
        )
    else:
        fig.subplots_adjust(left=0.08, right=0.985, top=0.88, bottom=0.28)

    # Place each annotation row below the actual rendered text, rather than
    # fixed axes fractions that can put a divider through the tick labels.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tick_boxes = [label.get_window_extent(renderer) for label in ax.get_xticklabels()]
    tick_bottom = min(box.y0 for box in tick_boxes)
    tick_top = max(box.y1 for box in tick_boxes)
    gap = (3 if compact_panel else 5) * fig.dpi / 72

    def axes_y(display_y: float) -> float:
        return float(ax.transAxes.inverted().transform((0, display_y))[1])

    spike_caption.set_y(axes_y((tick_bottom + tick_top) / 2))
    context_line_y = axes_y(tick_bottom - gap)
    context_text_y = axes_y(tick_bottom - 2 * gap)
    for line, label in context_artists:
        line.set_ydata([context_line_y, context_line_y])
        label.set_y(context_text_y)

    fig.canvas.draw()
    context_bottom = min(
        label.get_window_extent(renderer).y0 for _, label in context_artists
    )
    group_line_y = axes_y(context_bottom - gap)
    group_text_y = axes_y(context_bottom - 2 * gap)
    for line, label in group_artists:
        line.set_ydata([group_line_y, group_line_y])
        label.set_y(group_text_y)

    for suffix in (".png", ".svg", ".pdf"):
        options = {"dpi": 300} if suffix == ".png" else {}
        fig.savefig(output_stem.with_suffix(suffix), **options)
    plt.close(fig)


def main() -> None:
    args = parser().parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    sample_specs, group_order, level_order = read_sample_specs(
        args.sample_spec.expanduser().resolve()
    )
    metadata = (
        read_metadata(args.metadata.expanduser().resolve(), sample_specs)
        if args.metadata is not None
        else None
    )
    rows = read_comparison(
        args.genomes_in.expanduser().resolve(),
        "genomes in",
        metadata,
        sample_specs,
        duration_minutes=args.duration_minutes,
        allow_missing_aef=args.allow_missing_aef,
    )
    rows.extend(
        read_comparison(
            args.genomes_out.expanduser().resolve(),
            "genomes out",
            metadata,
            sample_specs,
            duration_minutes=args.duration_minutes,
            allow_missing_aef=args.allow_missing_aef,
        )
    )
    sort_rows(rows, group_order, level_order)
    missing_count = sum(math.isnan(float(row[aef_value_column(args.duration_minutes)])) for row in rows)
    if missing_count:
        print(
            f"Warning: {missing_count} of {len(rows)} AEF values are unavailable; "
            "marked N/A without bars and exported as blank values with aef_status=unavailable.",
            file=sys.stderr,
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_name = output_name_for_duration(args.duration_minutes)
    data_name = output_name
    if args.compact_panel:
        output_name += "_compact_panel"
    output_stem = output_dir / output_name
    write_plot_data(rows, output_dir / f"{data_name}_plot_data.csv", args.duration_minutes)
    draw_plot(
        rows,
        output_stem,
        group_order,
        level_order,
        compact_panel=args.compact_panel,
        duration_minutes=args.duration_minutes,
    )
    print(f"Wrote {len(rows)} plotting rows and figures to {output_dir}")


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
