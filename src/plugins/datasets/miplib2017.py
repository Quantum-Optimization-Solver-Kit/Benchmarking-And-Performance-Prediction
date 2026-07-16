"""MIPLIB 2017: the instance files and their status tags, folded into one table.

This vocabulary is the collection's own and stops here: `instance` is the only
column the pipeline requires of a dataset, so no stage downstream may assume
`difficulty` exists.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from core.registry import DATASETS

# Mutually exclusive, and together they cover the collection. `infeasible` is
# orthogonal to them: most infeasible instances are also `easy`, because proving
# infeasibility is quick.
DIFFICULTY_TAGS = ("easy", "hard", "open")

DEFAULT_INSTANCE_DIR = Path("data/MIPLIB/raw")
DEFAULT_INSTANCE_LIST_DIR = Path("data/MIPLIB/instance_list")

# What `ensure_available` says when the instances are not there. The collection is
# ~2 GB.
ACQUISITION_INSTRUCTIONS = """\
The MIPLIB 2017 collection is not vendored -- it is ~2 GB and is not ours to
redistribute. To provision it:

  1. Download the collection set from https://miplib.zib.de/download.html
     (the 'Collection Set' archive of *.mps.gz instances).
  2. Extract the instances so that they land in:
         {instance_dir}
  3. Download the instance lists ('Benchmark/Collection lists') and put the
     *.test tag files in:
         {instance_list_dir}
     Six are needed: easy-v*.test, hard-v*.test, open-v*.test,
     infeasible-v*.test, benchmark-v*.test.
"""


def read_tag_file(tag_file: Path) -> set[str]:
    """Read one MIPLIB *.test file into a set of instance filenames."""
    return {
        line.strip()
        for line in tag_file.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }


def resolve_tag_file(instance_list_dir: Path, tag: str) -> Path:
    """Find the tag file for a tag, handling MIPLIB's version suffixes.

    Matches on the prefix because the files are versioned (`open-v29.test`) and the
    version changes when MIPLIB updates. A hardcoded version reads a stale list
    silently.
    """
    matches = sorted(instance_list_dir.glob(f"{tag}-v*.test"))
    if not matches:
        raise FileNotFoundError(f"No tag file for '{tag}' in {instance_list_dir}")
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous tag files for '{tag}': {[m.name for m in matches]}. "
            "Keep exactly one version of each MIPLIB tag file."
        )
    return matches[0]


@DATASETS.register("miplib2017")
class Miplib2017Dataset:
    """The MIPLIB 2017 collection set."""

    name = "miplib2017"
    problem_type = "mip"

    def __init__(
        self,
        instance_dir: str | Path = DEFAULT_INSTANCE_DIR,
        instance_list_dir: str | Path = DEFAULT_INSTANCE_LIST_DIR,
    ) -> None:
        self.instance_dir = Path(instance_dir)
        self.instance_list_dir = Path(instance_list_dir)

    def ensure_available(self) -> None:
        """Check the instances and their tag files are on disk; say how to get them if not."""
        if not self.instance_dir.is_dir() or not any(
            self.instance_dir.glob("*.mps.gz")
        ):
            raise FileNotFoundError(
                f"No *.mps.gz instances in {self.instance_dir}.\n\n"
                + ACQUISITION_INSTRUCTIONS.format(
                    instance_dir=self.instance_dir,
                    instance_list_dir=self.instance_list_dir,
                )
            )

        for tag in (*DIFFICULTY_TAGS, "infeasible", "benchmark"):
            resolve_tag_file(self.instance_list_dir, tag)

    def describe_version(self) -> dict[str, str]:
        """Which tag files were read, by name and content.

        The names carry MIPLIB's version and the contents decide what a selection
        means, so two runs that selected 'hard' from different versions did not select
        the same experiment.
        """
        versions: dict[str, str] = {}
        for tag in (*DIFFICULTY_TAGS, "infeasible", "benchmark"):
            try:
                tag_file = resolve_tag_file(self.instance_list_dir, tag)
            except (FileNotFoundError, ValueError):
                continue
            digest = hashlib.sha256(tag_file.read_bytes()).hexdigest()[:12]
            versions[tag] = f"{tag_file.name}:{digest}"
        return versions

    def instances(
        self,
        difficulty: list[str] | None = None,
        benchmark_only: bool = False,
        limit: int = 0,
        **_: object,
    ) -> pd.DataFrame:
        """The selected instances. `limit = 0` means no cap.

        Keeps open instances by default: nobody has solved them, so they censor at the
        budget, and censored observations are what the survival model exploits.
        """
        self.ensure_available()

        instance_paths = sorted(self.instance_dir.glob("*.mps.gz"))
        difficulty_by_tag = {
            tag: read_tag_file(resolve_tag_file(self.instance_list_dir, tag))
            for tag in DIFFICULTY_TAGS
        }
        infeasible = read_tag_file(resolve_tag_file(self.instance_list_dir, "infeasible"))
        benchmark = read_tag_file(resolve_tag_file(self.instance_list_dir, "benchmark"))

        records = []
        for instance_path in instance_paths:
            name = instance_path.name

            difficulties = [
                tag for tag in DIFFICULTY_TAGS if name in difficulty_by_tag[tag]
            ]
            if len(difficulties) != 1:
                raise ValueError(
                    f"{name} carries {len(difficulties)} difficulty tags ({difficulties}); "
                    "expected exactly one. The tag files and the instance directory disagree."
                )

            records.append(
                {
                    "instance": name,
                    "difficulty": difficulties[0],
                    "is_infeasible": name in infeasible,
                    "is_benchmark": name in benchmark,
                    "size_bytes": instance_path.stat().st_size,
                }
            )

        manifest = pd.DataFrame.from_records(records)

        if difficulty:
            unknown = set(difficulty) - set(DIFFICULTY_TAGS)
            if unknown:
                raise ValueError(
                    f"unknown difficulty {sorted(unknown)}; MIPLIB's are "
                    f"{', '.join(DIFFICULTY_TAGS)}"
                )
            manifest = manifest[manifest["difficulty"].isin(difficulty)]
        if benchmark_only:
            manifest = manifest[manifest["is_benchmark"]]
        if limit:
            manifest = manifest.head(limit)

        return manifest.reset_index(drop=True)

    def instance_path(self, instance: str) -> Path:
        return self.instance_dir / instance
