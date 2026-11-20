from __future__ import annotations

import csv
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from matplotlib.text import Annotation


REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = REPO_ROOT / "analysis"
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

import plot_final_aef_wastewater_spikeins as plotting


class FinalAefPlotTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.spec = self.root / "sample_selection.csv"
        self.spec.write_text(
            "barcode,plot_group,spike_in_level,target_contains\n"
            "barcode1,Enterovirus,0.01,Enterovirus_example\n"
            "barcode2,Rhinovirus,0.01,Rhinovirus_example\n",
            encoding="utf-8",
        )
        self.summaries = []
        for context, offset in (("in", 0), ("out", 10)):
            path = self.root / f"{context}.csv"
            path.write_text(
                "barcode,target,Minimap-only AEF,ViroCatch AEF,sample_mixture\n"
                f"barcode1,Enterovirus_example,{2 + offset},{3 + offset},private-label\n"
                f"barcode2,Rhinovirus_example,{4 + offset},{5 + offset},private-label\n",
                encoding="utf-8",
            )
            self.summaries.append(path)

    def run_plot(self, output: Path, *extra_args: str) -> None:
        result = subprocess.run(
            [
                sys.executable,
                str(ANALYSIS_DIR / "plot_final_aef_wastewater_spikeins.py"),
                "--sample-spec", str(self.spec),
                "--genomes-in", str(self.summaries[0]),
                "--genomes-out", str(self.summaries[1]),
                "--output-dir", str(output),
                "--compact-panel",
                *extra_args,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def read_plot_rows(self, output: Path) -> list[dict[str, str]]:
        with (output / f"{plotting.OUTPUT_NAME}_plot_data.csv").open(
            newline="", encoding="utf-8"
        ) as handle:
            return list(csv.DictReader(handle))

    def test_public_plot_needs_no_spreadsheet_and_matches_annotated_figure(self) -> None:
        public = self.root / "public"
        self.run_plot(public)
        rows = self.read_plot_rows(public)
        self.assertEqual(len(rows), 8)
        self.assertEqual({row["plot_group"] for row in rows}, {"Enterovirus", "Rhinovirus"})
        expected = {
            ("barcode1", "genomes in", "minimap2"): 2,
            ("barcode1", "genomes in", "ViroCatch"): 3,
            ("barcode2", "genomes in", "minimap2"): 4,
            ("barcode2", "genomes in", "ViroCatch"): 5,
            ("barcode1", "genomes out", "minimap2"): 12,
            ("barcode1", "genomes out", "ViroCatch"): 13,
            ("barcode2", "genomes out", "minimap2"): 14,
            ("barcode2", "genomes out", "ViroCatch"): 15,
        }
        self.assertEqual(
            {
                (row["barcode"], row["genome_context"], row["method"]): float(row["final_aef_2h"])
                for row in rows
            },
            expected,
        )
        self.assertTrue(all(row["sample_name"] == row["spike_in_copies"] == "" for row in rows))
        self.assertNotIn("private-label", str(rows))
        for suffix in (".png", ".svg", ".pdf"):
            self.assertGreater(
                (public / f"{plotting.OUTPUT_NAME}_compact_panel{suffix}").stat().st_size,
                0,
            )

        metadata = self.root / "local_annotations.csv"
        metadata.write_text(
            "Sample name,Description,Spike-in amt,BC\n"
            "local-name-1,wastewater mixture,100,1\n"
            "local-name-2,wastewater mixture,200,2\n",
            encoding="utf-8",
        )
        annotated = self.root / "annotated"
        self.run_plot(annotated, "--metadata", str(metadata))
        annotated_rows = self.read_plot_rows(annotated)
        self.assertEqual(
            [row["final_aef_2h"] for row in annotated_rows],
            [row["final_aef_2h"] for row in rows],
        )
        self.assertEqual({row["sample_name"] for row in annotated_rows}, {"local-name-1", "local-name-2"})
        self.assertEqual({row["spike_in_copies"] for row in annotated_rows}, {"100", "200"})
        figure = f"{plotting.OUTPUT_NAME}_compact_panel.png"
        self.assertEqual((public / figure).read_bytes(), (annotated / figure).read_bytes())

    def test_missing_selected_barcode_is_rejected_without_spreadsheet(self) -> None:
        specs, _, _ = plotting.read_sample_specs(self.spec)
        specs["barcode3"] = specs["barcode1"]
        with self.assertRaisesRegex(ValueError, "missing expected barcodes: barcode3"):
            plotting.read_comparison(self.summaries[0], "genomes in", None, specs)

    def test_every_bar_has_its_aef_value_above_it_in_both_layouts(self) -> None:
        specs, groups, levels = plotting.read_sample_specs(self.spec)
        rows = []
        for path, context in zip(self.summaries, plotting.CONTEXT_ORDER):
            rows.extend(plotting.read_comparison(path, context, None, specs))
        for compact in (False, True):
            with self.subTest(compact_panel=compact):
                with mock.patch.object(plotting.plt, "close"):
                    plotting.draw_plot(
                        rows, self.root / f"labels_{compact}", groups, levels,
                        compact_panel=compact,
                    )
                    figure = plotting.plt.gcf()
                try:
                    axes = figure.axes[0]
                    labels = [text for text in axes.texts if isinstance(text, Annotation)]
                    self.assertEqual(len(labels), len(rows))
                    self.assertEqual(len(axes.patches), len(rows))
                    for bar, label in zip(axes.patches, labels):
                        self.assertEqual(label.get_text(), f"{bar.get_height():.2f}")
                        self.assertAlmostEqual(label.xy[0], bar.get_x() + bar.get_width() / 2)
                        self.assertEqual(label.xy[1], bar.get_height())
                        self.assertGreater(label.get_position()[1], 0)
                        self.assertEqual(label.get_va(), "bottom")
                finally:
                    plotting.plt.close(figure)

    def test_wrong_target_is_rejected_without_spreadsheet(self) -> None:
        specs, _, _ = plotting.read_sample_specs(self.spec)
        specs["barcode1"]["target_contains"] = "Unexpected_target"
        with self.assertRaisesRegex(ValueError, "Target mismatch for barcode1"):
            plotting.read_comparison(self.summaries[0], "genomes in", None, specs)

    def test_short_run_has_duration_aware_files_labels_and_data(self) -> None:
        output = self.root / "short"
        self.run_plot(output, "--duration-minutes", "15")
        name = plotting.output_name_for_duration(15)
        self.assertIn("15min", name)
        with (output / f"{name}_plot_data.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(float(row["duration_minutes"]) == 15 for row in rows))
        self.assertNotIn("final_aef_2h", rows[0])
        self.assertEqual(sorted(float(row["final_aef"]) for row in rows), [2, 3, 4, 5, 12, 13, 14, 15])
        self.assertTrue(all(row["sample_name"] == row["spike_in_copies"] == "" for row in rows))
        for suffix in (".png", ".svg", ".pdf"):
            self.assertGreater((output / f"{name}_compact_panel{suffix}").stat().st_size, 0)
        self.assertIn("Final AEF (15min)", (output / f"{name}_compact_panel.svg").read_text())
        self.assertFalse(any("2h" in path.name for path in output.iterdir()))

    def test_duration_validation_and_backward_compatible_names(self) -> None:
        self.assertEqual(plotting.output_name_for_duration(120), plotting.OUTPUT_NAME)
        self.assertEqual(plotting.duration_tag(60), "1h")
        self.assertEqual(plotting.duration_tag(0.5), "0.5min")
        for value in ("0", "-1", "nan", "inf", "-inf", "not-a-number"):
            with self.subTest(value=value):
                with self.assertRaises(plotting.argparse.ArgumentTypeError):
                    plotting.positive_duration(value)

    def test_unavailable_short_run_aef_is_rejected_with_useful_explanation(self) -> None:
        specs, _, _ = plotting.read_sample_specs(self.spec)
        for missing in ("", "nan", "NaN", " NA "):
            with self.subTest(missing=missing):
                self.summaries[0].write_text(
                    "barcode,target,Minimap-only AEF,ViroCatch AEF\n"
                    f"barcode1,Enterovirus_example,{missing},3\n"
                    "barcode2,Rhinovirus_example,4,5\n"
                )
                # Arbitrary strings are invalid, rather than treated as missing.
                message = "Invalid AEF" if missing.strip() == "NA" else "AEF is unavailable for barcode1"
                with self.assertRaisesRegex(ValueError, message):
                    plotting.read_comparison(
                        self.summaries[0], "genomes in", None, specs, duration_minutes=15,
                    )

    def missing_rows(self):
        specs, groups, levels = plotting.read_sample_specs(self.spec)
        self.summaries[0].write_text(
            "barcode,target,Minimap-only AEF,ViroCatch AEF\n"
            "barcode1,Enterovirus_example,,NaN\n"
            "barcode2,Rhinovirus_example,0,5\n"
        )
        rows = []
        for path, context in zip(self.summaries, plotting.CONTEXT_ORDER):
            rows.extend(plotting.read_comparison(
                path, context, None, specs, duration_minutes=15, allow_missing_aef=True,
            ))
        return rows, groups, levels

    def test_allow_missing_cli_exports_blank_status_and_preserves_zero(self) -> None:
        self.missing_rows()
        output = self.root / "missing"
        self.run_plot(output, "--duration-minutes", "15", "--allow-missing-aef")
        name = plotting.output_name_for_duration(15)
        with (output / f"{name}_plot_data.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 8)
        missing = [row for row in rows if row["aef_status"] == "unavailable"]
        self.assertEqual(len(missing), 2)
        self.assertTrue(all(row["final_aef"] == "" for row in missing))
        available = [row for row in rows if row["aef_status"] == "available"]
        self.assertEqual(len(available), 6)
        self.assertIn(0, [float(row["final_aef"]) for row in available])
        for suffix in (".png", ".svg", ".pdf"):
            self.assertGreater((output / f"{name}_compact_panel{suffix}").stat().st_size, 0)
        svg = (output / f"{name}_compact_panel.svg").read_text()
        self.assertIn("N/A: AEF unavailable (not zero).", svg)
        self.assertIn("0.00", svg)

    def test_missing_values_have_annotations_but_no_bars_in_both_layouts(self) -> None:
        rows, groups, levels = self.missing_rows()
        for compact in (False, True):
            with self.subTest(compact_panel=compact):
                with mock.patch.object(plotting.plt, "close"):
                    plotting.draw_plot(
                        rows, self.root / f"missing_{compact}", groups, levels,
                        compact_panel=compact, duration_minutes=15,
                    )
                    figure = plotting.plt.gcf()
                try:
                    axes = figure.axes[0]
                    labels = [text for text in axes.texts if isinstance(text, Annotation)]
                    self.assertEqual(len(labels), 8)
                    self.assertEqual(sum(label.get_text() == "N/A" for label in labels), 2)
                    self.assertEqual(sum(label.get_text() == "0.00" for label in labels), 1)
                    self.assertEqual(len(axes.patches), 6)
                    self.assertEqual([text.get_text() for text in axes.get_legend().get_texts()], plotting.METHOD_ORDER)
                finally:
                    plotting.plt.close(figure)

    def test_all_missing_and_all_zero_values_have_valid_axes(self) -> None:
        rows, groups, levels = self.missing_rows()
        for all_missing in (False, True):
            for compact in (False, True):
                with self.subTest(all_missing=all_missing, compact_panel=compact):
                    values = [{**row, "final_aef": math.nan if all_missing else 0.0} for row in rows]
                    with mock.patch.object(plotting.plt, "close"):
                        plotting.draw_plot(
                            values, self.root / f"empty_{all_missing}_{compact}", groups, levels,
                            compact_panel=compact, duration_minutes=15,
                        )
                        figure = plotting.plt.gcf()
                    try:
                        axes = figure.axes[0]
                        self.assertGreater(axes.get_ylim()[1], 0)
                        self.assertEqual(len(axes.patches), 0 if all_missing else 8)
                        self.assertEqual(len(axes.get_legend().get_texts()), 2)
                    finally:
                        plotting.plt.close(figure)

    def test_allow_missing_does_not_hide_invalid_numbers_or_structural_errors(self) -> None:
        specs, _, _ = plotting.read_sample_specs(self.spec)
        for bad in ("oops", "inf", "-inf"):
            with self.subTest(value=bad):
                self.summaries[0].write_text(
                    "barcode,target,Minimap-only AEF,ViroCatch AEF\n"
                    f"barcode1,Enterovirus_example,{bad},3\n"
                    "barcode2,Rhinovirus_example,4,5\n"
                )
                with self.assertRaisesRegex(ValueError, "Invalid AEF|Infinite AEF"):
                    plotting.read_comparison(
                        self.summaries[0], "genomes in", None, specs, allow_missing_aef=True,
                    )
        self.summaries[0].write_text(
            "barcode,target,Minimap-only AEF,ViroCatch AEF\n"
            "barcode1,Enterovirus_example,2\n"
            "barcode2,Rhinovirus_example,4,5\n"
        )
        with self.assertRaisesRegex(ValueError, "Missing CSV field"):
            plotting.read_comparison(self.summaries[0], "genomes in", None, specs, allow_missing_aef=True)
        for invalid in ("missing barcode", "wrong target"):
            with self.subTest(invalid=invalid):
                self.summaries[0].write_text(
                    "barcode,target,Minimap-only AEF,ViroCatch AEF\n"
                    "barcode1,Wrong_target,2,3\n"
                )
                with self.assertRaises(ValueError):
                    plotting.read_comparison(
                        self.summaries[0], "genomes in", None,
                        specs if invalid == "missing barcode" else {"barcode1": specs["barcode1"]},
                        allow_missing_aef=True,
                    )

    def test_complete_two_hour_plot_is_identical_with_optional_mode(self) -> None:
        default = self.root / "default_complete"
        optional = self.root / "optional_complete"
        self.run_plot(default)
        self.run_plot(optional, "--allow-missing-aef")
        default_rows = self.read_plot_rows(default)
        optional_rows = self.read_plot_rows(optional)
        self.assertNotIn("aef_status", default_rows[0])
        self.assertTrue(all(row.pop("aef_status") == "available" for row in optional_rows))
        self.assertEqual(default_rows, optional_rows)
        filename = f"{plotting.OUTPUT_NAME}_compact_panel.png"
        self.assertEqual((default / filename).read_bytes(), (optional / filename).read_bytes())

    def test_short_compact_legend_does_not_cover_bar_labels(self) -> None:
        specs, groups, levels = plotting.read_sample_specs(self.spec)
        rows = []
        for path, context in zip(self.summaries, plotting.CONTEXT_ORDER):
            rows.extend(plotting.read_comparison(path, context, None, specs, duration_minutes=15))
        with mock.patch.object(plotting.plt, "close"):
            plotting.draw_plot(
                rows, self.root / "short_legend", groups, levels,
                compact_panel=True, duration_minutes=15,
            )
            figure = plotting.plt.gcf()
        try:
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            axes = figure.axes[0]
            legend_box = axes.get_legend().get_window_extent(renderer)
            for label in axes.texts:
                if isinstance(label, Annotation):
                    self.assertFalse(legend_box.overlaps(label.get_window_extent(renderer)))
        finally:
            plotting.plt.close(figure)

    def test_dividers_clear_tick_context_and_group_labels(self) -> None:
        specs, groups, levels = plotting.read_sample_specs(self.spec)
        for duration in (15, 120):
            rows = []
            for path, context in zip(self.summaries, plotting.CONTEXT_ORDER):
                rows.extend(plotting.read_comparison(
                    path, context, None, specs, duration_minutes=duration,
                ))
            for compact in (False, True):
                with self.subTest(duration=duration, compact_panel=compact):
                    with mock.patch.object(plotting.plt, "close"):
                        plotting.draw_plot(
                            rows, self.root / f"spacing_{duration}_{compact}", groups, levels,
                            compact_panel=compact, duration_minutes=duration,
                        )
                        figure = plotting.plt.gcf()
                    try:
                        figure.canvas.draw()
                        renderer = figure.canvas.get_renderer()
                        axes = figure.axes[0]
                        tick_bottom = min(
                            label.get_window_extent(renderer).y0
                            for label in axes.get_xticklabels()
                        )
                        context_labels = [
                            label for label in axes.texts
                            if label.get_text() in plotting.CONTEXT_ORDER
                        ]
                        group_labels = [
                            label for label in axes.texts if label.get_text() in groups
                        ]
                        # Only hierarchy dividers use the blended data-x/axes-y transform.
                        dividers = [line for line in axes.lines if not line.get_clip_on()]
                        self.assertEqual(len(dividers), len(context_labels) + len(group_labels))
                        context_lines = dividers[:len(context_labels)]
                        group_lines = dividers[len(context_labels):]
                        for line, label in zip(context_lines, context_labels):
                            line_y = line.get_transform().transform(line.get_xydata())[0, 1]
                            self.assertLess(line_y + 2, tick_bottom)
                            self.assertLess(label.get_window_extent(renderer).y1 + 2, line_y)
                        context_bottom = min(label.get_window_extent(renderer).y0 for label in context_labels)
                        for line, label in zip(group_lines, group_labels):
                            line_y = line.get_transform().transform(line.get_xydata())[0, 1]
                            self.assertLess(line_y + 2, context_bottom)
                            self.assertLess(label.get_window_extent(renderer).y1 + 2, line_y)
                            self.assertGreater(label.get_window_extent(renderer).y0, 0)
                    finally:
                        plotting.plt.close(figure)


if __name__ == "__main__":
    unittest.main()
