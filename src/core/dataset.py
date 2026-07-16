"""Where instances come from.

A dataset says whether its instances are on disk, lists the ones an experiment
selected, and turns a name into a path.

`instances()` must return an `instance` column. That is the whole schema. A
dataset may add columns of its own, like MIPLIB's difficulty tags, but no stage
may expect them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import pandas as pd

INSTANCE_COLUMN = "instance"


@runtime_checkable
class Dataset(Protocol):
    """A collection of instances an experiment can be run over."""

    # Must equal the key this class is registered under.
    name: str
    # One kind per dataset, unlike a solver, which may read several formats.
    problem_type: str

    def ensure_available(self) -> None:
        """Raise if the instances are not on disk, saying how to get them.

        Instances are large and licensed in various ways, so they are not
        shipped with the code. Downloading them here is fine; saying how is the
        minimum.
        """
        ... # denotes stub, same as pass

    def describe_version(self) -> dict[str, str]:
        """What identifies the snapshot these instances came from."""
        ...

    def instances(self, **selection: object) -> pd.DataFrame:
        """The selected instances, with at least an `instance` column.

        Takes `selection` from the config's `[dataset]` section, so each dataset
        defines its own selectors.
        """
        ...

    def instance_path(self, instance: str) -> Path:
        """Where the named instance's file lives."""
        ...
