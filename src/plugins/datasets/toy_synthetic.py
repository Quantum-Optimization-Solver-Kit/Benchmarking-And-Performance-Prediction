"""A synthetic dataset that needs no download: the reference implementation.

Lets the whole pipeline run in seconds with no CPLEX licence and no MIPLIB, so the
suite is runnable in CI. An instance is a text file holding a size, a hardness and a
family.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from core.registry import DATASETS

# Under the data directory like any other dataset.
DEFAULT_ROOT = Path("data/toy")


@DATASETS.register("toy_synthetic")
class ToySyntheticDataset:
    """Instances generated in-process, deterministically, from their own index."""

    name = "toy_synthetic"
    problem_type = "toy"

    def __init__(self, root: str | Path = DEFAULT_ROOT) -> None:
        self.root = Path(root)

    def ensure_available(self) -> None:
        """Makes the data rather than explaining how to obtain it: it is synthetic."""
        self.root.mkdir(parents=True, exist_ok=True)

    def describe_version(self) -> dict[str, str]:
        return {"generator": "toy_synthetic/1"}

    def _write(self, index: int) -> Path:
        """One instance file.

        Hashes the name rather than drawing from a random stream.
        """
        name = f"toy_{index:04d}"
        digest = hashlib.sha256(name.encode()).digest()

        path = self.root / f"{name}.json"
        path.write_text(
            json.dumps(
                {
                    "name": name,
                    # What the toy extractor describes and the toy solver's runtime is
                    # derived from.
                    "size": 10 + digest[0] % 90,
                    "hardness": digest[1] / 255.0,
                    "family": digest[2] % 3,
                }
            )
        )
        return path

    def instances(self, limit: int = 40, **_: object) -> pd.DataFrame:
        self.ensure_available()

        records = []
        for index in range(limit):
            path = self._write(index)
            payload = json.loads(path.read_text())
            records.append(
                {
                    "instance": path.name,
                    # A dataset's own descriptive columns stay in instances.csv. The
                    # model matrix is built from the extractor's output.
                    "family": payload["family"],
                    "size_bytes": path.stat().st_size,
                }
            )
        return pd.DataFrame.from_records(records)

    def instance_path(self, instance: str) -> Path:
        return self.root / instance
