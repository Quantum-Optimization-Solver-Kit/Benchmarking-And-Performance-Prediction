"""Stage 4b: fit one task's model for one solver, and report on a held-out split.

Holds out a stratified test set.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from core.config import load_experiment
from core.layout import RunLayout
from core.manifest import require_agreement, read_parameter, update_manifest
from core.tasks import FittedModel, PredictionTask

logger = logging.getLogger("train")


def split_train_test(
    stratify_on: np.ndarray, test_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out a test set.

    Stratifies on labels the task supplies.
    For `runtime_aft` those are the censoring indicator.
    """
    indices = np.arange(len(stratify_on))
    return train_test_split(
        indices,
        test_size=test_fraction,
        random_state=seed,
        stratify=stratify_on,
    )


def bootstrap_metrics(
    task: PredictionTask,
    model: FittedModel,
    features: pd.DataFrame,
    targets: pd.DataFrame,
    params: dict[str, Any],
    samples: int,
    seed: int,
    confidence: float = 0.95,
) -> dict[str, dict[str, float]]:
    """A percentile interval for every metric, by resampling the test set.

    Resamples rows and re-scores through `task.evaluate`.
    """
    rng = np.random.default_rng(seed)
    count = len(features)

    # Seeded from the full sample so every metric has an entry even if no resample
    # could define it.
    collected: dict[str, list[float]] = {
        name: [] for name in task.evaluate(model, features, targets, params)
    }

    for _ in range(samples):
        resample = rng.integers(0, count, size=count)
        try:
            metrics = task.evaluate(
                model, features.iloc[resample], targets.iloc[resample], params
            )
        except ZeroDivisionError:
            # lifelines raises this when a resample holds no comparable pair.
            continue

        for name, value in metrics.items():
            if np.isfinite(value):
                collected.setdefault(name, []).append(float(value))

    tail = (1.0 - confidence) / 2.0
    summary: dict[str, dict[str, float]] = {}
    for name, values in collected.items():
        if not values:
            summary[name] = {
                "mean": float("nan"),
                "low": float("nan"),
                "high": float("nan"),
                "defined_samples": 0,
            }
            continue
        array = np.asarray(values, dtype=float)
        summary[name] = {
            "mean": float(array.mean()),
            "low": float(np.quantile(array, tail)),
            "high": float(np.quantile(array, 1.0 - tail)),
            "defined_samples": int(array.size),
        }
    return summary


def write_model_manifest(
    path: Path,
    config: Any,
    task_name: str,
    solver: str,
    task_params: dict[str, Any],
    feature_names: list[str],
    artifacts: list[str],
    run_id: str,
    host: dict[str, Any],
) -> None:
    """The record that makes a trained model self-describing.
    """
    manifest = {
        "task": task_name,
        "solver": solver,
        "problem_type": config.problem_type,
        "feature_extractor": {
            "plugin": config.extractor.name,
            "params": config.extractor.parameters(),
            "version": config.extractor.describe_version(),
        },
        "feature_names": feature_names,
        "task_params": task_params,
        "artifacts": artifacts,
        "trained_from_run": run_id,
        "host": host,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--solver", required=True)
    parser.add_argument("--task", required=True)
    arguments = parser.parse_args()

    config = load_experiment(arguments.config)
    layout = RunLayout(arguments.run_dir)
    task = config.tasks[arguments.task]
    params = dict(config.task_params[arguments.task])

    model_dir = layout.model_dir(arguments.task, arguments.solver)
    for subdirectory in ("model", "optuna", "metrics", "predictions", "logs"):
        (model_dir / subdirectory).mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.FileHandler(model_dir / "logs" / "train.log"),
            logging.StreamHandler(),
        ],
    )

    # From the manifest.
    time_budget_sec = require_agreement(
        layout.manifest,
        f"stages.solvers_{arguments.solver}.time_budget_sec",
        config.time_budget_sec(arguments.solver),
        "time_budget_sec",
    )
    params["time_budget_sec"] = time_budget_sec

    table = pd.read_csv(layout.model_matrix(arguments.task, arguments.solver))
    target_columns = task.target_columns()
    instances = table["instance"].to_numpy()
    targets = table[target_columns]
    features = table.drop(columns=["instance"] + target_columns)

    logger.info(
        "%d instances, %d features, task '%s', solver '%s'",
        len(table), features.shape[1], arguments.task, arguments.solver,
    )

    stratify_on = task.stratification_labels(targets)
    train_index, test_index = split_train_test(
        stratify_on=stratify_on,
        test_fraction=float(params["test_fraction"]),
        seed=int(params["seed"]),
    )
    train_features = features.iloc[train_index]
    test_features = features.iloc[test_index]
    train_targets = targets.iloc[train_index]
    test_targets = targets.iloc[test_index]

    logger.info("split: %d train | %d test", len(train_index), len(test_index))

    model = task.fit(train_features, train_targets, params, model_dir)

    test_metrics = task.evaluate(model, test_features, test_targets, params)
    test_interval = bootstrap_metrics(
        task=task,
        model=model,
        features=test_features,
        targets=test_targets,
        params=params,
        samples=int(params["bootstrap_samples"]),
        seed=int(params["seed"]),
    )
    # In-sample and not a result.
    train_metrics = task.evaluate(model, train_features, train_targets, params)

    metric_rows = [
        {
            "metric": name,
            "split": "test",
            "value": value,
            "interval_low": test_interval[name]["low"],
            "interval_high": test_interval[name]["high"],
            "bootstrap_samples": test_interval[name]["defined_samples"],
        }
        for name, value in test_metrics.items()
    ] + [
        {
            "metric": name,
            "split": "train_in_sample",
            "value": value,
            "interval_low": np.nan,
            "interval_high": np.nan,
            "bootstrap_samples": 0,
        }
        for name, value in train_metrics.items()
    ]
    pd.DataFrame(metric_rows).to_csv(model_dir / "metrics" / "test_metrics.csv", index=False)

    # The stratification check: the two shares side by side.
    pd.DataFrame(
        [
            {
                "split": "train",
                "instances": len(train_index),
                "stratum_share": float(np.mean(stratify_on[train_index])),
            },
            {
                "split": "test",
                "instances": len(test_index),
                "stratum_share": float(np.mean(stratify_on[test_index])),
            },
        ]
    ).to_csv(model_dir / "metrics" / "dataset_split.csv", index=False)

    predictions = pd.DataFrame({"instance": instances})
    predictions["split"] = ""
    predictions.loc[train_index, "split"] = "train"
    predictions.loc[test_index, "split"] = "test"
    for column, values in model.predict(features).columns().items():
        predictions[column] = values
    for column in target_columns:
        predictions[column] = targets[column].to_numpy()
    predictions.to_csv(model_dir / "predictions" / "predictions.csv", index=False)

    artifacts = model.save(RunLayout.model_artifacts_dir(model_dir))
    RunLayout.feature_names(model_dir).write_text(
        json.dumps(list(features.columns), indent=2) + "\n"
    )
    write_model_manifest(
        path=RunLayout.model_manifest(model_dir),
        config=config,
        task_name=arguments.task,
        solver=arguments.solver,
        task_params=params,
        feature_names=list(features.columns),
        artifacts=artifacts,
        run_id=layout.run_id,
        host=read_parameter(layout.manifest, "host"),
    )


    update_manifest(
        layout.manifest,
        f"model_{arguments.task}_{arguments.solver}",
        {
            "task": arguments.task,
            "solver": arguments.solver,
            "params": config.task_params[arguments.task],
            "time_budget_sec": time_budget_sec,
            "train_instances": len(train_index),
            "test_instances": len(test_index),
        },
    )

    logger.info("")
    logger.info("held-out test set (%d instances), bootstrap 95%% interval:", len(test_index))
    for name, value in test_metrics.items():
        interval = test_interval[name]
        logger.info(
            "  %-42s %.4f  [%.4f, %.4f]", name, value, interval["low"], interval["high"]
        )


if __name__ == "__main__":
    main()
