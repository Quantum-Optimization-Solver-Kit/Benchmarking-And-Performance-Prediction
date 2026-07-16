"""What is being predicted.

A task turns solver runs into targets, fits a model, and reports on it. Tasks
differ in their target: `runtime_aft` derives a censoring interval from terminal
runs; a convergence-curve task would fit curve parameters from traces.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import optuna
import pandas as pd

from core.solvers import Observation


@runtime_checkable
class Prediction(Protocol):
    """What a model says about the rows it was given."""

    def columns(self) -> dict[str, Any]:
        """The prediction as named arrays, for `predictions.csv`."""
        ...

    def summary(self) -> dict[str, Any]:
        """One instance's prediction as flat scalars. Raises if given more."""
        ...


@runtime_checkable
class FittedModel(Protocol):
    """A trained model."""

    def save(self, directory: Path) -> list[str]:
        """Write the files needed to reload this, and return their names.

        The names go in the model manifest, so a task owning several models can
        still be reloaded.
        """
        ...

    @classmethod
    def load(cls, directory: Path) -> "FittedModel":
        """Rebuild from what `save` wrote, without the pipeline that trained it."""
        ...

    def predict(self, features: pd.DataFrame) -> Prediction:
        ...


@runtime_checkable
class PredictionTask(Protocol):
    """One thing that can be predicted from an instance's descriptors."""

    # Must equal the name it is registered under.
    name: str
    # What a solver must produce for this task to learn from. Checked against the
    # solvers' `produces` when the config loads.
    requires: Observation

    def build_targets(
        self, runs: pd.DataFrame, run_dir: Path, params: dict[str, Any]
    ) -> pd.DataFrame:
        """Turn solver runs into the columns to fit, plus `instance`.

        Takes `run_dir` so a task consuming traces can open them.
        """
        ...

    def target_columns(self) -> list[str]:
        """The columns `build_targets` adds. Everything else is a feature."""
        ...

    def stratification_labels(self, targets: pd.DataFrame) -> np.ndarray:
        """The class of each instance, for the hold-out and the tuning folds.

        For `runtime_aft` it is the censoring flag, since censored instances are the
        minority and their share must not drift between the split.

        note: `xgb.cv(stratified=True)` cannot do this: it stratifies on the label, and
        an AFT label is an interval, not a class.
        """
        ...

    def search_space(self, trial: optuna.Trial, params: dict[str, Any]) -> dict[str, Any]:
        """One Optuna trial's hyperparameters."""
        ...

    def fit(
        self,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        params: dict[str, Any],
        output_dir: Path,
    ) -> FittedModel:
        """Fit on these instances, and write search to `output_dir`.
        """
        ...

    def load_model(self, directory: Path) -> FittedModel:
        """Reload what `FittedModel.save` wrote.
        """
        ...

    def prediction_row(
        self, prediction: Prediction, params: dict[str, Any]
    ) -> dict[str, Any]:
        """One instance's prediction"""
        ...

    def render_prediction(self, row: dict[str, Any]) -> list[str]:
        """The lines stage 6 prints"""
        ...

    def evaluate(
        self,
        model: FittedModel,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        params: dict[str, Any],
    ) -> dict[str, float]:
        """Score a model on these rows.

        Must depend only on the rows given: the bootstrap resamples them and
        calls this again.
        """
        ...

    # Reporting. Stage 5 reads the CSVs stage 4b wrote, never the model, so it can
    # redraw without refitting.

    def reported_metrics(self) -> list[tuple[str, str]]:
        """(metric name, label) pairs, in the order to show them."""
        ...

    def overfitting_check(self) -> list[str]:
        """The metrics worth showing train against test."""
        ...

    def commentary(self, test_metrics: dict[str, float]) -> list[str]:
        """Findings worth flagging to the reader. Usually empty."""
        ...

    def plots(
        self,
        predictions: pd.DataFrame,
        test_metrics: dict[str, float],
        bootstrap: dict[str, dict[str, float]],
        params: dict[str, Any],
        output_dir: Path,
    ) -> None:
        """Draw this task's figures from the held-out predictions."""
        ...
