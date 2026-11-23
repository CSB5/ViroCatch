"""Keep published command examples aligned with the real analysis interfaces."""
from __future__ import annotations

import re
import shlex
import subprocess
import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import analyze_minimap_playback as minimap
import analyze_virocatch_playback as virocatch
import compare_playback_outputs as comparison
import plot_final_aef_wastewater_spikeins as plotting


class ReleaseInstructionTests(unittest.TestCase):
    def test_documented_shell_snippets_have_valid_bash_syntax(self) -> None:
        for relative in (
            "README.md", "assets/README.md",
            "reproducibility/wastewater_playback/README.md",
        ):
            document = (ROOT / relative).read_text()
            for index, block in enumerate(re.findall(r"```bash\n(.*?)```", document, re.S)):
                with self.subTest(document=relative, block=index):
                    result = subprocess.run(
                        ["bash", "-n"], input=block, text=True,
                        capture_output=True, check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_wastewater_analysis_commands_match_current_argument_parsers(self) -> None:
        document = (ROOT / "reproducibility/wastewater_playback/README.md").read_text()
        parsers = {
            "analysis/analyze_minimap_playback.py": minimap.build_parser,
            "analysis/analyze_virocatch_playback.py": virocatch.build_parser,
            "analysis/compare_playback_outputs.py": comparison.build_parser,
            "analysis/plot_final_aef_wastewater_spikeins.py": plotting.parser,
        }
        commands = []
        for block in re.findall(r"```bash\n(.*?)```", document, re.S):
            lines = iter(block.splitlines())
            for line in lines:
                if not line.startswith("python analysis/") or not line.endswith("\\"):
                    continue
                command = line[:-1]
                for continuation in lines:
                    command += " " + continuation.rstrip("\\")
                    if not continuation.endswith("\\"):
                        break
                commands.append(shlex.split(command))
        self.assertEqual(len(commands), 7)
        for command in commands:
            with self.subTest(script=command[1]):
                self.check_analysis_arguments(command, parsers)

    def check_analysis_arguments(self, command, parsers) -> None:
        args = parsers[command[1]]().parse_args(command[2:])
        self.assertIsNone(getattr(args, "metadata", None))
        self.assertIsNone(getattr(args, "metadata_csv", None))
        if "analyze_" in command[1]:
            self.assertEqual(args.adaptive_condition, "virocatch")
            self.assertEqual(args.mapq_min, 20)
            self.assertEqual(args.time_bin_seconds, 60)
            self.assertEqual(args.control_target_pseudocount, 1.0)
            self.assertTrue(args.rebuild_truth_cache)
        if "plot_final_" in command[1]:
            self.assertEqual(args.duration_minutes, 120)

    def test_public_docs_focus_on_deployment_and_two_hour_reproduction(self) -> None:
        for relative in ("README.md", "reproducibility/wastewater_playback/README.md"):
            text = (ROOT / relative).read_text()
            for private_detail in ("PLAYBACK_MINUTES", "validation_15min", "short-15-minute-validation-route", "private acceptance"):
                self.assertNotIn(private_detail, text)
        guide = (ROOT / "reproducibility/wastewater_playback/README.md").read_text()
        self.assertIn("--duration-minutes 120", guide)
        self.assertIn("2 hours", guide)

    def test_main_readme_retains_installation_and_deployment_help(self) -> None:
        document = (ROOT / "README.md").read_text()
        for required in (
            "## Install", "torch.cuda.is_available()",
            "## Add the matched deployment release", "## Validate and run",
            "## Repository contents", "## Troubleshooting",
            "## Development and licensing",
        ):
            self.assertIn(required, document)

    def test_preflight_failure_preserves_shell_for_documented_recovery(self) -> None:
        for relative in ("README.md", "reproducibility/wastewater_playback/README.md"):
            document = (ROOT / relative).read_text()
            block = next(
                block for block in re.findall(r"```bash\n(.*?)```", document, re.S)
                if "if ! bash scripts/check_minknow_dorado.sh; then" in block
            )
            script = 'set -euo pipefail\nbash() { return 1; }\n' + block + '\nprintf "recovery reachable\\n"\n'
            with self.subTest(document=relative):
                result = subprocess.run(["bash"], input=script, text=True, capture_output=True, check=False)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("Stop here:", result.stdout)
                self.assertIn("recovery reachable", result.stdout)

    def test_main_guide_prepares_outputs_and_validates_comparison_before_sequencing(self) -> None:
        document = (ROOT / "README.md").read_text()
        self.assertIn("256 control channels", document)
        self.assertLess(document.index('sudo chmod 2775 "$PLAYBACK_OUTPUT"'), document.index('export DEVICE=MS00000'))
        comparison_start = document.index("To run the included minimap2-only comparison")
        comparison = document[comparison_start:]
        self.assertLess(comparison.index("readfish validate configs/readfish_minimap_control.toml"), comparison.index("Start a **new, separate MinKNOW run**"))

    def test_wastewater_capture_checks_its_own_bundle(self) -> None:
        document = (ROOT / "reproducibility/wastewater_playback/README.md").read_text()
        self.assertIn('bash scripts/capture_environment.sh "$OUTPUTS_DIR/environment" \\\n  "$DATA_ROOT/checksums.sha256"', document)

    def test_playback_commands_match_each_conditions_method_and_assets(self) -> None:
        document = (ROOT / "reproducibility/wastewater_playback/README.md").read_text()
        blocks = [
            block for block in re.findall(r"```bash\n(.*?)```", document, re.S)
            if 'bash scripts/run_readfish_playback.sh ' in block
        ]
        self.assertEqual(len(blocks), 4)
        observed = set()
        for block in blocks:
            tokens = shlex.split(" ".join(
                line.rstrip("\\") for line in block.splitlines()
                if not line.startswith("#")
            ))
            values = dict(token.split("=", 1) for token in tokens[:3])
            condition = values["RUN_NAME"]
            observed.add(condition)
            self.assertEqual(values["OUTPUT_ROOT"], f"$RUNS_DIR/{condition}")
            self.assertEqual(values["TOML"], f"$DATA_ROOT/configs/{condition}.toml")
            self.assertEqual(tokens[3:], [
                "bash", "scripts/run_readfish_playback.sh", condition.split("_targets_")[0],
            ])
        self.assertEqual(observed, {
            f"{method}_targets_{context}"
            for method in ("minimap", "virocatch") for context in ("in", "out")
        })

    def test_download_template_matches_two_part_fresh_playback_layout(self) -> None:
        template = yaml.safe_load(
            (ROOT / "reproducibility/wastewater_playback/inputs.example.yaml").read_text()
        )
        dataset = template["dataset"]
        self.assertFalse(dataset["historical_outputs_included"])
        self.assertEqual(dataset["source_fast5"]["filename"], "source.fast5")
        self.assertTrue(dataset["assets_archive"]["filename"].endswith(".tar.gz"))
        for value in template["inputs"].values():
            self.assertTrue(value.startswith(dataset["installation_root"] + "/"))


if __name__ == "__main__":
    unittest.main()
