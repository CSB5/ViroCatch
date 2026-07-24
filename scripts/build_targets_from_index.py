#!/usr/bin/env python3
"""Create a readfish target CSV covering every contig in a minimap2 index."""

from __future__ import annotations

import argparse
from pathlib import Path

import mappy


REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--index",
        type=Path,
        default=REPO_ROOT / "assets/indexes/sr_train_matched_k13_w5.mmi",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "assets/targets/viral_targets.csv",
    )
    args = parser.parse_args()

    index = args.index.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not index.is_file():
        raise FileNotFoundError(index)
    aligner = mappy.Aligner(str(index))
    if not aligner:
        raise RuntimeError(f"Could not load minimap2 index: {index}")

    rows: list[str] = []
    for contig in aligner.seq_names:
        sequence = aligner.seq(contig)
        if sequence is None:
            raise RuntimeError(f"Could not recover sequence length for {contig}")
        length = len(sequence)
        rows.extend((f"{contig},0,{length},+", f"{contig},0,{length},-"))

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(rows) + "\n")
    print(f"Wrote {len(rows)} strand-specific targets to {output}")


if __name__ == "__main__":
    main()
