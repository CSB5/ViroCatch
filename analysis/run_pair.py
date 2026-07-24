#!/usr/bin/env python3
"""Run minimap-only, ViroCatch, and comparison analyses as one workflow."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ANALYSIS_DIR = Path(__file__).resolve().parent


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Generate two corrected-AEF analyses and their comparison."
    )
    result.add_argument("--minimap-playback-dir", type=Path, required=True)
    result.add_argument("--minimap-readfish-dir", type=Path, required=True)
    result.add_argument("--virocatch-playback-dir", type=Path, required=True)
    result.add_argument("--virocatch-readfish-dir", type=Path, required=True)
    result.add_argument("--truth-reference", type=Path, required=True)
    result.add_argument("--output-root", type=Path, required=True)
    result.add_argument(
        "--analysis-group",
        action="append",
        required=True,
        metavar="SPECIES=BARCODE1,BARCODE2",
    )
    result.add_argument("--metadata-csv", type=Path)
    result.add_argument("--mapq-min", type=int, default=20)
    result.add_argument("--time-bin-seconds", type=float, default=60.0)
    result.add_argument("--rebuild-truth-cache", action="store_true")
    result.add_argument("--no-side-by-side", action="store_true")
    return result


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    args = parser().parse_args()
    output_root = args.output_root.expanduser().resolve()
    minimap_output = output_root / "minimap_only"
    virocatch_output = output_root / "virocatch"
    comparison_output = output_root / "comparison"

    common = [
        "--truth-reference",
        str(args.truth_reference.expanduser().resolve()),
        "--mapq-min",
        str(args.mapq_min),
        "--time-bin-seconds",
        str(args.time_bin_seconds),
    ]
    for group in args.analysis_group:
        common.extend(["--analysis-group", group])
    if args.rebuild_truth_cache:
        common.append("--rebuild-truth-cache")

    run(
        [
            sys.executable,
            str(ANALYSIS_DIR / "analyze_minimap_playback.py"),
            "--playback-dir",
            str(args.minimap_playback_dir),
            "--readfish-dir",
            str(args.minimap_readfish_dir),
            "--output-dir",
            str(minimap_output),
            *common,
        ]
    )
    run(
        [
            sys.executable,
            str(ANALYSIS_DIR / "analyze_virocatch_playback.py"),
            "--playback-dir",
            str(args.virocatch_playback_dir),
            "--readfish-dir",
            str(args.virocatch_readfish_dir),
            "--output-dir",
            str(virocatch_output),
            *common,
        ]
    )

    comparison_command = [
        sys.executable,
        str(ANALYSIS_DIR / "compare_playback_outputs.py"),
        "--analysis",
        f"Minimap-only={minimap_output}",
        "--analysis",
        f"ViroCatch={virocatch_output}",
        "--output-dir",
        str(comparison_output),
    ]
    if args.metadata_csv:
        comparison_command.extend(["--metadata-csv", str(args.metadata_csv)])
    if args.no_side_by_side:
        comparison_command.append("--no-side-by-side")
    run(comparison_command)


if __name__ == "__main__":
    main()
