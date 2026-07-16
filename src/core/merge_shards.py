"""Join a stage's shard files into one CSV.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import pandas as pd


def merge_shard_files(
    shard_paths: list[Path],
    output_path: Path,
    allow_empty: bool,
) -> int:
    """Concatenate shard CSVs into one file. Returns the number of rows written."""
    frames = []
    header: list[str] | None = None

    for shard_path in sorted(shard_paths):
        # A shard whose instances all failed leaves a zero-byte file.
        if shard_path.stat().st_size == 0:
            continue
        frame = pd.read_csv(shard_path)
        if header is None:
            header = list(frame.columns)
        if not frame.empty:
            frames.append(frame)

    if frames:
        merged = pd.concat(frames, ignore_index=True)
    elif allow_empty and header is not None:
        # Legitimately empty: a failures file with no failures is good.
        merged = pd.DataFrame(columns=header)
    else:
        sys.exit(
            f"ERROR: {len(shard_paths)} shard files matched but none contained any "
            "rows. The stage ran and produced nothing."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False)
    return len(merged)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pattern",
        required=True,
        help="Glob matching the shard parts, e.g. 'results/x/features.part-*.csv'",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--remove-parts",
        action="store_true",
        help="Delete the shard parts once they are merged.",
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Accept a merge with zero rows. Use for outputs where empty is a "
             "valid result, such as a failures file with no failures.",
    )
    arguments = parser.parse_args()

    shard_paths = [Path(match) for match in glob.glob(arguments.pattern)]
    if not shard_paths:
        sys.exit(
            f"ERROR: no shard files matched {arguments.pattern!r}. "
            "The stage produced no output at all."
        )

    row_count = merge_shard_files(shard_paths, arguments.output, arguments.allow_empty)
    print(f"Merged {len(shard_paths)} shards -> {arguments.output} ({row_count} rows)")

    if arguments.remove_parts:
        for shard_path in shard_paths:
            shard_path.unlink()


if __name__ == "__main__":
    main()
