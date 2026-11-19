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
            for duration in (15, 120):
                with self.subTest(script=command[1], duration=duration):
                    self.check_analysis_arguments(command, parsers, duration)

    def check_analysis_arguments(self, command, parsers, duration) -> None:
        arguments = [arg.replace("$PLAYBACK_MINUTES", str(duration)) for arg in command[2:]]
        args = parsers[command[1]]().parse_args(arguments)
        self.assertIsNone(getattr(args, "metadata", None))
        self.assertIsNone(getattr(args, "metadata_csv", None))
        if "analyze_" in command[1]:
            self.assertEqual(args.adaptive_condition, "virocatch")
            self.assertEqual(args.mapq_min, 20)
            self.assertEqual(args.time_bin_seconds, 60)
            self.assertEqual(args.control_target_pseudocount, 1.0)
            self.assertTrue(args.rebuild_truth_cache)
        if "plot_final_" in command[1]:
            self.assertEqual(args.duration_minutes, duration)

    def test_short_and_full_profile_paths_are_separate(self) -> None:
        document = (ROOT / "reproducibility/wastewater_playback/README.md").read_text()
        block = next(
            block for block in re.findall(r"```bash\n(.*?)```", document, re.S)
            if 'case "$PLAYBACK_MINUTES" in' in block
        )
        for minutes, expected in ((15, "runs/validation_15min"), (120, "runs")):
            script = (
                f'REPO_ROOT=/tmp/guide-profile-test\nPLAYBACK_MINUTES={minutes}\n'
                + block + '\nprintf "CHECK:%s\\n" "$RUNS_DIR"\n'
            )
            result = subprocess.run(["bash"], input=script, capture_output=True, text=True, check=True)
            self.assertIn(f"CHECK:/tmp/guide-profile-test/{expected}\n", result.stdout)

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
