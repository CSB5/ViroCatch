#!/usr/bin/env python3
"""Verify and link an external private benchmark bundle into the repository."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path


BENCHMARK_ID = "benchmark-minimap-virocatch-v1"
REQUIRED_PATHS = (
    "manifests/experiment.json",
    "manifests/checksums.sha256",
    "playback/source.fast5",
    "runtime/viral_index.mmi",
    "runtime/viral_model.ckpt",
    "runtime/model_config.yaml",
    "runtime/viral_targets.csv",
    "analysis/truth_reference.fasta",
    "analysis/barcode_metadata.csv",
)
CHECKSUM_LINE = re.compile(r"^([0-9a-f]{64})  (.+)$")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_bundle(
    bundle_root: Path, pinned_checksum_file: Path, skip_checksums: bool
) -> None:
    for relative in REQUIRED_PATHS:
        path = bundle_root / relative
        if not path.is_file():
            raise SystemExit(f"Missing required bundle file: {path}")

    if skip_checksums:
        return

    for line_number, raw_line in enumerate(
        pinned_checksum_file.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw_line:
            continue
        match = CHECKSUM_LINE.fullmatch(raw_line)
        if match is None:
            raise SystemExit(
                f"Invalid checksum entry at {pinned_checksum_file}:{line_number}"
            )
        expected, relative_text = match.groups()
        relative = Path(relative_text)
        if relative.is_absolute() or ".." in relative.parts:
            raise SystemExit(f"Unsafe checksum path: {relative_text}")
        path = bundle_root / relative
        if not path.is_file():
            raise SystemExit(f"Checksum file is missing: {path}")
        actual = sha256(path)
        if actual != expected:
            raise SystemExit(
                f"Checksum mismatch for {relative_text}: "
                f"expected {expected}, got {actual}"
            )
        print(f"OK  {relative_text}")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Verify and link the private minimap-only versus ViroCatch benchmark bundle."
    )
    parser.add_argument("bundle_root", type=Path)
    parser.add_argument(
        "--skip-checksums",
        action="store_true",
        help="Check required files only (use only after a successful checksum verification).",
    )
    args = parser.parse_args()

    bundle_root = args.bundle_root.expanduser().resolve()
    pinned_checksum_file = (
        repo_root
        / "configs"
        / "benchmarks"
        / BENCHMARK_ID
        / "bundle_checksums.sha256"
    )
    verify_bundle(bundle_root, pinned_checksum_file, args.skip_checksums)

    link = repo_root / ".virocatch-assets" / BENCHMARK_ID
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if link.resolve() != bundle_root:
            raise SystemExit(f"Existing link points elsewhere: {link}")
    elif link.exists():
        raise SystemExit(f"Refusing to replace existing path: {link}")
    else:
        link.symlink_to(bundle_root, target_is_directory=True)

    print(f"Benchmark ready: {link} -> {bundle_root}")


if __name__ == "__main__":
    main()
