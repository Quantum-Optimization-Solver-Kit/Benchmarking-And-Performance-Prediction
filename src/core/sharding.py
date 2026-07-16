"""Splitting work across parallel shards.

A stage runs N processes, each taking a slice of the instances and writing its
own file. They do not coordinate, so a crashed shard is cheap to re-run.

Which shard owns an instance comes from a hash of its name.
"""

from __future__ import annotations

import zlib
from pathlib import Path


def shard_of(item_identifier: str, number_of_shards: int) -> int:
    """Return the shard index that owns the given item."""
    if number_of_shards < 1:
        raise ValueError(f"number_of_shards must be >= 1, got {number_of_shards}")
    checksum = zlib.crc32(item_identifier.encode("utf-8"))
    return checksum % number_of_shards


def select_shard(
    item_identifiers: list[str],
    shard_index: int,
    number_of_shards: int,
) -> list[str]:
    """Filter a list of items down to those owned by one shard."""
    if not 0 <= shard_index < number_of_shards:
        raise ValueError(
            f"shard_index {shard_index} out of range for {number_of_shards} shards"
        )
    return [
        identifier
        for identifier in item_identifiers
        if shard_of(identifier, number_of_shards) == shard_index
    ]


def shard_output_path(final_output_path: Path, shard_index: int) -> Path:
    """Derive a shard's private output path from the stage's final output path.

    ``features.csv`` with shard 3 becomes ``features.part-0003.csv``.
    """
    return final_output_path.with_suffix(f".part-{shard_index:04d}{final_output_path.suffix}")
