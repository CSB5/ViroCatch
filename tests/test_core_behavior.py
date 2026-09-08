from __future__ import annotations

import argparse
import contextlib
import io
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = REPO_ROOT / "analysis"
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

import analyze_minimap_playback as playback
from _cli import run_cli
from viral_poc.ml_ani_benchmark import AniBinaryLightningModule
from viral_poc.ml_features import encode_dna_batch_tensors, tensorize_batch
from viral_poc.runtime_config import ensure_runtime_taxonomy_counts


def small_model_config() -> dict:
    return {
        "model": {
            "name": "test",
            "type": "dna_cnn_ani_oe",
            "max_len": 20,
            "vocab_size": 5,
            "embedding_dim": 4,
            "channels": 8,
            "kernel_size": 3,
            "num_blocks": 2,
            "dropout": 0.0,
            "hidden_dim": 6,
        },
        "data": {
            "runtime_taxonomy_counts": {
                "num_species": 5,
                "num_genus": 3,
                "num_family": 2,
            }
        },
    }


class PlaybackArgumentTests(unittest.TestCase):
    def test_normalize_barcode_accepts_numbers_and_names(self) -> None:
        self.assertEqual(playback.normalize_barcode("7"), "barcode07")
        self.assertEqual(playback.normalize_barcode("Barcode12"), "barcode12")

    def test_normalize_barcode_rejects_invalid_text(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid barcode"):
            playback.normalize_barcode("sample-7")

    def test_analysis_groups_deduplicate_barcodes_in_input_order(self) -> None:
        args = argparse.Namespace(
            target_species=None,
            barcodes=None,
            analysis_group=["Enterovirus=2,barcode02,1"],
        )
        self.assertEqual(
            playback.parse_analysis_groups(args),
            [("Enterovirus", ["barcode02", "barcode01"])],
        )

    def test_numeric_analysis_options_must_be_positive(self) -> None:
        args = argparse.Namespace(
            mapq_min=20,
            time_bin_seconds=0,
            control_target_pseudocount=1,
        )
        with self.assertRaisesRegex(ValueError, "time-bin-seconds"):
            playback.validate_analysis_args(args)

    def test_generated_channel_map_covers_channels_absent_from_readfish(self) -> None:
        readfish = playback.pd.DataFrame(
            {"channel": [1, 2], "condition": ["virocatch", "control"]}
        )
        with tempfile.TemporaryDirectory() as tmp:
            channel_map = Path(tmp) / "channels.toml"
            channel_map.write_text(
                """
[conditions.0]
name = "virocatch"
channels = [1, 3]

[conditions.1]
name = "control"
channels = [2, 4]
""".lstrip(),
                encoding="utf-8",
            )
            result = playback.fixed_channel_conditions(
                readfish, "virocatch", "minimap_only", channel_map
            )

        self.assertEqual(
            result,
            {1: "minimap_only", 2: "control", 3: "minimap_only", 4: "control"},
        )


class CommandLineFailureTests(unittest.TestCase):
    def test_expected_user_error_is_concise(self) -> None:
        def fail() -> None:
            raise FileNotFoundError("input file is missing")

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            exit_code = run_cli(fail)

        self.assertEqual(exit_code, 1)
        self.assertEqual(stderr.getvalue(), "Error: input file is missing\n")

    def test_unexpected_programming_error_keeps_traceback(self) -> None:
        def fail() -> None:
            raise KeyError("unexpected")

        with self.assertRaises(KeyError):
            run_cli(fail)

    def test_missing_filename_is_rendered_without_errno_details(self) -> None:
        def fail() -> None:
            Path("missing.csv").open()

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            exit_code = run_cli(fail)

        self.assertEqual(exit_code, 1)
        self.assertEqual(stderr.getvalue(), "Error: File does not exist: missing.csv\n")


class RuntimeModelTests(unittest.TestCase):
    def test_dna_tensorization_pads_and_masks(self) -> None:
        ids, mask = encode_dna_batch_tensors(["ACNT"], 6, torch)
        self.assertEqual(ids.tolist(), [[0, 1, 4, 3, 4, 4]])
        self.assertEqual(mask.tolist(), [[1.0, 1.0, 1.0, 1.0, 0.0, 0.0]])

    def test_original_runtime_model_returns_one_logit_per_read(self) -> None:
        config = small_model_config()
        model = AniBinaryLightningModule(config).eval()
        batch = tensorize_batch(
            [
                {"sequence": "ACGTNACGT", "label": 0},
                {"sequence": "TTTT", "label": 0},
            ],
            config["model"]["type"],
            config["model"],
        )
        with torch.no_grad():
            logits = model(batch)
        self.assertEqual(tuple(logits.shape), (2,))
        self.assertTrue(math.isfinite(float(logits[0])))

    def test_runtime_config_uses_pinned_taxonomy_counts(self) -> None:
        config = small_model_config()
        result, counts, inferred = ensure_runtime_taxonomy_counts(
            config, "checkpoint-not-needed.ckpt"
        )
        self.assertFalse(inferred)
        self.assertEqual(result["data"]["runtime_taxonomy_counts"], counts)


class ReadfishPatchTests(unittest.TestCase):
    def test_patch_installer_copies_original_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / "readfish"
            (package / "plugins").mkdir(parents=True)
            (package / "entry_points").mkdir()
            (package / "__about__.py").write_text(
                '__version__ = "2024.3.0"\n', encoding="utf-8"
            )
            env = os.environ.copy()
            env["READFISH_PACKAGE_DIR"] = str(package)
            subprocess.run(
                ["bash", "scripts/install_readfish_virocatch_patch.sh"],
                cwd=REPO_ROOT,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            expected = {
                "_config.py": package / "_config.py",
                "_statistics.py": package / "_statistics.py",
                "_mappy.py": package / "plugins" / "_mappy.py",
                "utils.py": package / "plugins" / "utils.py",
                "targets.py": package / "entry_points" / "targets.py",
                "virocatch.py": package / "plugins" / "virocatch.py",
            }
            for source_name, destination in expected.items():
                self.assertEqual(
                    destination.read_bytes(),
                    (REPO_ROOT / "readfish_plugin" / source_name).read_bytes(),
                )

    def test_patch_installer_reports_missing_readfish_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_package = Path(tmp) / "missing-readfish"
            env = os.environ.copy()
            env["READFISH_PACKAGE_DIR"] = str(missing_package)
            result = subprocess.run(
                ["bash", "scripts/install_readfish_virocatch_patch.sh"],
                cwd=REPO_ROOT,
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("Readfish package directory does not exist", result.stderr)

    def test_patch_installer_rejects_unsupported_readfish_before_copying(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / "readfish"
            (package / "plugins").mkdir(parents=True)
            (package / "entry_points").mkdir()
            (package / "__about__.py").write_text(
                '__version__ = "2024.2.0"\n', encoding="utf-8"
            )
            original_config = package / "_config.py"
            original_config.write_text("original\n", encoding="utf-8")
            env = os.environ.copy()
            env["READFISH_PACKAGE_DIR"] = str(package)

            result = subprocess.run(
                ["bash", "scripts/install_readfish_virocatch_patch.sh"],
                cwd=REPO_ROOT,
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 1)
            self.assertIn("Unsupported Readfish version: 2024.2.0", result.stderr)
            self.assertIn("no files were changed", result.stderr)
            self.assertEqual(original_config.read_text(encoding="utf-8"), "original\n")
            self.assertFalse((package / "plugins" / "virocatch.py").exists())

    def test_patch_uses_original_viral_poc_runtime(self) -> None:
        source = (REPO_ROOT / "readfish_plugin" / "_mappy.py").read_text()
        self.assertIn(
            "from viral_poc.ml_ani_benchmark import AniBinaryLightningModule",
            source,
        )
        self.assertIn("from viral_poc.ml_features import tensorize_batch", source)


if __name__ == "__main__":
    unittest.main()
