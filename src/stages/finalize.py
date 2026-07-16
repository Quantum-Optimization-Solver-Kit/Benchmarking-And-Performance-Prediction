"""Close out a sharded stage: merge the parts, summarize, record the manifest.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from core.config import ExperimentConfig, load_experiment
from core.layout import RunLayout
from core.manifest import update_manifest
from core.merge_shards import merge_shard_files
from core.sharding import shard_output_path


def merge(final_path: Path, allow_empty: bool) -> int:
    """Concatenate a stage's shard parts into its final output, then remove them."""
    pattern = shard_output_path(final_path, 0).name.replace("part-0000", "part-*")
    parts = sorted(final_path.parent.glob(pattern))
    if not parts:
        raise SystemExit(
            f"ERROR: no shard parts matched {final_path.parent / pattern}. "
            "The stage produced no output at all."
        )
    rows = merge_shard_files(parts, final_path, allow_empty)
    for part in parts:
        part.unlink()
    return rows


def finalize_features(config: ExperimentConfig, layout: RunLayout) -> None:
    extractor = config.extractor
    features_path = layout.features(extractor.name)

    feature_rows = merge(features_path, allow_empty=False)
    failure_rows = merge(layout.feature_failures(extractor.name), allow_empty=True)

    features = pd.read_csv(features_path)

    sentinel_counts: dict[str, int] = {}
    if extractor.missing_sentinel is not None:
        for column in features.columns:
            if column == "instance":
                continue
            numeric = pd.to_numeric(features[column], errors="coerce")
            count = int((numeric == extractor.missing_sentinel).sum())
            if count:
                sentinel_counts[column] = count

    summary = {
        "extractor": extractor.name,
        "instances": feature_rows,
        "failures": failure_rows,
        "columns": len(features.columns),
        "missing_sentinel": extractor.missing_sentinel,
        "sentinel_counts": sentinel_counts,
    }
    layout.features_summary(extractor.name).write_text(json.dumps(summary, indent=2) + "\n")

    update_manifest(
        layout.manifest,
        "features",
        {
            "plugin": {
                "name": extractor.name,
                "params": extractor.parameters(),
                "version": extractor.describe_version(),
            },
            "instances": feature_rows,
            "failures": failure_rows,
            "num_shards": config.run.num_shards,
            "max_parallel": config.run.max_parallel,
        },
    )

    print(f"features : {feature_rows} instances, {len(features.columns)} columns")
    print(f"failures : {failure_rows} instances")
    if sentinel_counts:
        uniformly_missing = [
            name for name, count in sentinel_counts.items() if count == feature_rows
        ]
        if uniformly_missing:
            print(
                f"  WARNING: {len(uniformly_missing)} column(s) are the sentinel for "
                f"every instance -- the extractor never computed them: "
                f"{', '.join(sorted(uniformly_missing))}"
            )


def finalize_solver(config: ExperimentConfig, layout: RunLayout, solver_name: str) -> None:
    solver = config.solvers[solver_name]
    params = config.solver_params[solver_name]

    row_count = merge(layout.runs(solver_name), allow_empty=False)
    runs = pd.read_csv(layout.runs(solver_name))

    update_manifest(
        layout.manifest,
        f"solvers_{solver_name}",
        {
            "plugin": {
                "name": solver.name,
                "params": params,
                "version": solver.describe_version(),
            },
            "time_budget_sec": config.time_budget_sec(solver_name),
            "threads_per_solve": int(params.get("threads", 1)),
            "produces": solver.produces.value,
            "num_shards": config.run.num_shards,
            "max_parallel": config.run.max_parallel,
            "core_count": os.cpu_count(),
            "instances": row_count,
        },
    )

    print(f"{solver_name}: {row_count} runs")
    counts = runs["status"].value_counts().to_dict()
    for status, count in sorted(counts.items(), key=lambda item: -item[1]):
        print(f"  {status:20s} {count:5d}")
    censored = int(runs["censored"].sum())
    print(
        f"  {'-> censored':20s} {censored:5d} of {row_count} "
        f"({censored / max(row_count, 1):.0%})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=["features", "solver"])
    parser.add_argument("--solver", help="Required when --stage solver.")
    arguments = parser.parse_args()

    config = load_experiment(arguments.config)
    layout = RunLayout(arguments.run_dir)

    if arguments.stage == "features":
        finalize_features(config, layout)
    else:
        if not arguments.solver:
            parser.error("--solver is required when --stage solver")
        finalize_solver(config, layout, arguments.solver)


if __name__ == "__main__":
    main()
