"""Stage 2: compute the explanatory variables for one shard of the instances.

One process, one shard, two output parts: the feature rows and the instances that
produced none. Knows nothing about the other shards.

Records a failed instance with a reason rather than dropping it, because what a
feature stage lost decides which rows can be trained on at all.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

from core.config import load_experiment
from core.features import ExtractionFailure
from core.layout import RunLayout
from core.sharding import select_shard, shard_output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--shard-id", required=True, type=int)
    parser.add_argument("--num-shards", required=True, type=int)
    arguments = parser.parse_args()

    config = load_experiment(arguments.config)
    layout = RunLayout(arguments.run_dir)
    extractor = config.extractor

    all_instances = pd.read_csv(layout.instances)["instance"].tolist()
    shard_instances = select_shard(
        all_instances, arguments.shard_id, arguments.num_shards
    )

    feature_rows: list[dict[str, str]] = []
    failures: list[ExtractionFailure] = []

    for instance_name in shard_instances:
        result = extractor.extract(config.dataset.instance_path(instance_name))
        if isinstance(result, ExtractionFailure):
            failures.append(result)
            print(
                f"[{result.reason.value}] {instance_name}: {result.detail}",
                file=sys.stderr,
            )
        else:
            feature_rows.append(result)

    features_part = shard_output_path(
        layout.features(extractor.name), arguments.shard_id
    )
    failures_part = shard_output_path(
        layout.feature_failures(extractor.name), arguments.shard_id
    )
    features_part.parent.mkdir(parents=True, exist_ok=True)

    if feature_rows:
        with features_part.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(feature_rows[0].keys()))
            writer.writeheader()
            writer.writerows(feature_rows)
    else:
        features_part.write_text("")

    with failures_part.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["instance", "reason", "detail"])
        for failure in failures:
            writer.writerow([failure.instance, failure.reason.value, failure.detail])

    print(
        f"shard {arguments.shard_id}/{arguments.num_shards}: "
        f"{len(feature_rows)} extracted, {len(failures)} failed "
        f"({len(shard_instances)} assigned)"
    )


if __name__ == "__main__":
    main()
