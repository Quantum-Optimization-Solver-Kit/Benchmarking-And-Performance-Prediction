"""Stage 1: record which instances this experiment is about.

Later stages read their work list from this table. `instance` is the only column this stage requires.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from core.config import load_experiment
from core.dataset import INSTANCE_COLUMN
from core.layout import RunLayout
from core.manifest import update_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    arguments = parser.parse_args()

    # Validates the whole experiment.
    config = load_experiment(arguments.config)
    layout = RunLayout(arguments.run_dir)

    instances = config.dataset.instances(**config.dataset_selection)

    if INSTANCE_COLUMN not in instances.columns:
        sys.exit(
            f"ERROR: dataset '{config.dataset.name}' produced no '{INSTANCE_COLUMN}' "
            f"column. It is the one column the pipeline requires."
        )
    if instances.empty:
        sys.exit("ERROR: instance selection is empty; nothing downstream could run.")

    layout.dataset_dir.mkdir(parents=True, exist_ok=True)
    instances.to_csv(layout.instances, index=False)

    layout.config.write_text(config.resolved_toml)

    summary = {
        "instances": len(instances),
        "columns": list(instances.columns),
    }
    layout.dataset_summary.write_text(json.dumps(summary, indent=2) + "\n")

    update_manifest(
        layout.manifest,
        "dataset",
        {
            "experiment": config.name,
            "problem_type": config.problem_type,
            "config_source": str(config.source_path),
            "plugin": {
                "name": config.dataset.name,
                "params": config.dataset_selection,
                "version": config.dataset.describe_version(),
            },
            "instances": len(instances),
        },
    )

    print(f"Wrote {len(instances)} instances to {layout.instances}")


if __name__ == "__main__":
    main()
