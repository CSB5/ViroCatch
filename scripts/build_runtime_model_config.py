#!/usr/bin/env python3
"""Create a path-free inference YAML and infer taxonomy counts from a checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from viral_poc.runtime_config import build_runtime_model_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create a deployment model YAML containing the model architecture "
            "and checkpoint-derived taxonomy-head dimensions."
        )
    )
    parser.add_argument("--training-config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--force", action="store_true", help="Replace an existing output file."
    )
    args = parser.parse_args()

    output = args.output.expanduser().resolve()
    if output.exists() and not args.force:
        raise SystemExit(f"Output already exists (use --force to replace): {output}")

    with args.training_config.expanduser().resolve().open(encoding="utf-8") as handle:
        training_config = yaml.safe_load(handle)
    if not isinstance(training_config, dict):
        raise SystemExit("Training configuration must contain a YAML mapping")

    runtime = build_runtime_model_config(training_config, args.checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        yaml.safe_dump(runtime, sort_keys=False),
        encoding="utf-8",
    )

    counts = runtime["data"]["runtime_taxonomy_counts"]
    print(f"Wrote runtime model configuration: {output}")
    print(
        "Taxonomy counts: "
        f"species={counts['num_species']} "
        f"genus={counts['num_genus']} "
        f"family={counts['num_family']}"
    )


if __name__ == "__main__":
    main()
