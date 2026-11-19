from __future__ import annotations

import csv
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
        self.summaries[0].write_text(
            "barcode,target,Minimap-only AEF,ViroCatch AEF\n"
            "barcode1,Enterovirus_example,nan,3\n"
            "barcode2,Rhinovirus_example,4,5\n"
        )
        specs, _, _ = plotting.read_sample_specs(self.spec)
        with self.assertRaisesRegex(ValueError, "short validation run may need more data"):
            plotting.read_comparison(
                self.summaries[0], "genomes in", None, specs, duration_minutes=15,
            )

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


if __name__ == "__main__":
    unittest.main()
