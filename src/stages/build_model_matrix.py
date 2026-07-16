"""Stage 4a: join the descriptors to the solver runs, and derive the task's targets.

Asks the task for its targets and knows nothing about their meaning.

Decides which instances the model is trained on, so it names what it excluded and
why in exclusions.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from core.config import load_experiment
from core.features import ExtractorSpec
from core.layout import RunLayout
from core.manifest import update_manifest
from core.solvers import SolverStatus
from features.encoding import encode_raw_features, is_feature_column


def build_model_matrix(
    features: pd.DataFrame,
    runs: pd.DataFrame,
    targets: pd.DataFrame,
    target_columns: list[str],
    spec: ExtractorSpec,
    drop_unusable: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join the two stages outputs, and account for every instance either one lost.

    An inner join: an instance is usable only with both features and a run. Returns
    the matrix and report.
    """
    warnings: list[str] = []

    error_instances: list[str] = []
    usable_runs = runs
    if drop_unusable:
        errored = runs["status"] == SolverStatus.ERROR.value
        error_instances = sorted(runs.loc[errored, "instance"])
        usable_runs = runs[~errored]

    featured = set(features["instance"])
    attempted = set(runs["instance"])
    observed = set(usable_runs["instance"])

    features_without_run = sorted(featured - attempted)
    runs_without_features = sorted(observed - featured)

    usable_targets = targets[targets["instance"].isin(observed)]

    # Sentinel -> NaN and one-hot, before anything measures how much a column varies:
    encoded = encode_raw_features(features, spec)

    combined = encoded.merge(usable_targets, on="instance", how="inner")
    if combined.empty:
        raise ValueError(
            "No instance has both features and a solver run. The two stages "
            "disagree about which instances they ran on."
        )

    target_set = frozenset(target_columns)
    feature_names = [
        column
        for column in combined.columns
        if is_feature_column(column, target_set)
    ]

    varying = [
        name for name in feature_names if combined[name].nunique(dropna=True) > 1
    ]

    # Both are dropped, but they are different findings and the report must not merge
    # them. Entirely missing means the extractor never computed it.
    dropped = set(feature_names) - set(varying)
    all_missing = sorted(name for name in dropped if combined[name].isna().all())
    constant = sorted(dropped - set(all_missing))

    model_matrix = combined[["instance"] + varying + list(target_columns)].copy()
    final_feature_count = len(varying)

    report: dict[str, Any] = {
        "inputs": {
            "features_instances": len(features),
            "runs_instances": len(runs),
            "extractor": spec.name,
        },
        "dropped_error_rows": {
            "count": len(error_instances),
            "instances": error_instances,
        },
        "join": {
            "matched_instances": len(model_matrix),
            "features_without_run": {
                "count": len(features_without_run),
                "instances": features_without_run,
            },
            "runs_without_features": {
                "count": len(runs_without_features),
                "instances": runs_without_features,
            },
        },
        "columns": {
            "candidate_feature_count": len(feature_names),
            "dropped_all_missing": {"count": len(all_missing), "columns": all_missing},
            "dropped_constant": {"count": len(constant), "columns": constant},
            "final_feature_count": final_feature_count,
        },
        "warnings": warnings,
    }

    return model_matrix, report


def exclusions_table(report: dict[str, Any]) -> pd.DataFrame:
    """The by-name record of everything the stage dropped, one row each.
    """
    join = report["join"]
    columns = report["columns"]

    groups: list[tuple[str, list[str], str]] = [
        ("dropped_error_row", report["dropped_error_rows"]["instances"],
         "the solver run errored, so it describes the harness, not the instance"),
        ("features_without_run", join["features_without_run"]["instances"],
         "has features but was never given a solver run"),
        ("runs_without_features", join["runs_without_features"]["instances"],
         "was solved but the extractor could not describe it"),
        ("dropped_column_all_missing", columns["dropped_all_missing"]["columns"],
         "entirely missing: the extractor never computed it"),
        ("dropped_column_constant", columns["dropped_constant"]["columns"],
         "computed, but does not vary across these instances"),
    ]

    rows = [
        {"kind": kind, "name": name, "reason": reason}
        for kind, names, reason in groups
        for name in names
    ]
    return pd.DataFrame(rows, columns=["kind", "name", "reason"])


def print_report(report: dict[str, Any], output_path: Path) -> None:
    """Render the report that was just persisted."""
    inputs = report["inputs"]
    join = report["join"]
    columns = report["columns"]

    print(f"features : {inputs['features_instances']} instances")
    print(f"runs     : {inputs['runs_instances']} instances")

    if report["dropped_error_rows"]["count"]:
        print(f"  dropped {report['dropped_error_rows']['count']} rows whose solver run errored")
    if join["features_without_run"]["count"]:
        print(f"  dropped {join['features_without_run']['count']} instances with no run")
    if join["runs_without_features"]["count"]:
        print(f"  dropped {join['runs_without_features']['count']} instances with no features")
    if columns["dropped_all_missing"]["count"]:
        print(f"  dropped {columns['dropped_all_missing']['count']} never-computed columns: "
              f"{columns['dropped_all_missing']['columns']}")
    if columns["dropped_constant"]["count"]:
        print(f"  dropped {columns['dropped_constant']['count']} constant columns: "
              f"{columns['dropped_constant']['columns']}")

    print()
    print(f"model matrix -> {output_path}")
    print(f"  features  : {columns['final_feature_count']}")

    for warning in report["warnings"]:
        print(f"  WARNING: {warning}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--solver", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--keep-unusable", action="store_true",
                        help="Keep rows whose solver run errored. Off by default.")
    arguments = parser.parse_args()

    config = load_experiment(arguments.config)
    layout = RunLayout(arguments.run_dir)
    task = config.tasks[arguments.task]
    params = config.task_params[arguments.task]

    features = pd.read_csv(layout.features(config.extractor.name))
    runs = pd.read_csv(layout.runs(arguments.solver))

    targets = task.build_targets(runs, arguments.run_dir, params)

    model_matrix, report = build_model_matrix(
        features=features,
        runs=runs,
        targets=targets,
        target_columns=task.target_columns(),
        spec=config.extractor.spec(),
        drop_unusable=not arguments.keep_unusable,
    )

    output = layout.model_matrix(arguments.task, arguments.solver)
    output.parent.mkdir(parents=True, exist_ok=True)
    model_matrix.to_csv(output, index=False)

    # Persisted before printed.
    exclusions_table(report).to_csv(
        layout.model_matrix_exclusions(arguments.task, arguments.solver), index=False
    )

    print_report(report, output)

    update_manifest(
        layout.manifest,
        f"model_matrix_{arguments.task}_{arguments.solver}",
        {
            "task": arguments.task,
            "solver": arguments.solver,
            "extractor": config.extractor.name,
            "instances": len(model_matrix),
            "features": report["columns"]["final_feature_count"],
        },
    )

    if len(model_matrix) == 0:
        sys.exit("ERROR: the model matrix is empty. There is nothing to fit.")


if __name__ == "__main__":
    main()
