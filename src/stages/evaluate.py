"""Stage 5: redraw the figures for the held-out predictions, and print they content.

Separate from training so figures can be redrawn without refitting. Writes no numbers
of its own. Training wrote them to metrics/test_metrics.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from core.config import load_experiment
from core.layout import RunLayout
from core.manifest import require_agreement


def render(value: float) -> str:
    return "--" if not np.isfinite(value) else f"{value:.4f}"


def render_interval(low: float, high: float) -> str:
    if not (np.isfinite(low) and np.isfinite(high)):
        return "--"
    return f"[{low:.4f}, {high:.4f}]"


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

    params["time_budget_sec"] = require_agreement(
        layout.manifest,
        f"stages.solvers_{arguments.solver}.time_budget_sec",
        config.time_budget_sec(arguments.solver),
        "time_budget_sec",
    )

    model_dir = layout.model_dir(arguments.task, arguments.solver)
    predictions_path = model_dir / "predictions" / "predictions.csv"
    if not predictions_path.is_file():
        raise SystemExit(
            f"ERROR: no predictions in {model_dir}. Run the training stage first."
        )

    predictions = pd.read_csv(predictions_path)
    metrics = pd.read_csv(model_dir / "metrics" / "test_metrics.csv")

    test = predictions[predictions["split"] == "test"]
    if test.empty:
        raise SystemExit(
            "No test rows in predictions.csv. Training wrote no held-out split."
        )

    by_split = {split: rows.set_index("metric") for split, rows in metrics.groupby("split")}
    test_metrics = by_split["test"]["value"].to_dict()
    bootstrap = {
        name: {"low": row["interval_low"], "high": row["interval_high"]}
        for name, row in by_split["test"].iterrows()
    }
    train_metrics = (
        by_split["train_in_sample"]["value"].to_dict()
        if "train_in_sample" in by_split
        else {}
    )

    figures_dir = model_dir / "figs"
    figures_dir.mkdir(parents=True, exist_ok=True)
    task.plots(test, test_metrics, bootstrap, params, figures_dir)

    print(f"{arguments.task} / {arguments.solver}: {len(test)} held-out instances")
    print()
    print(f"  {'metric':<42} {'test':>8}  95% interval")
    for name, label in task.reported_metrics():
        value = float(test_metrics.get(name, np.nan))
        interval = bootstrap.get(name, {})
        print(
            f"  {label:<42} {render(value):>8}  "
            f"{render_interval(interval.get('low', np.nan), interval.get('high', np.nan))}"
        )

    if train_metrics:
        print()
        print("  overfitting check -- the training column is in-sample, so it is not a")
        print("  result. The gap between the two columns is the point.")
        print()
        print(f"  {'metric':<42} {'train':>8} {'test':>8}")
        for name in task.overfitting_check():
            print(
                f"  {name:<42} {render(float(train_metrics.get(name, np.nan))):>8} "
                f"{render(float(test_metrics.get(name, np.nan))):>8}"
            )

    for note in task.commentary(test_metrics):
        print()
        print(note)

    print()
    for figure in sorted(figures_dir.glob("*.png")):
        print(f"figure: {figure}")


if __name__ == "__main__":
    main()
