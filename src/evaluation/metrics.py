"""How a runtime model is scored.

A censored instance has no runtime, only a lower bound, so an error on the label
cannot score everything. The metrics:

* every instance, by ordering only: the concordance index.
* solved instances, where a runtime exists and an error can be measured:
  Spearman, log10-RMSE.
* the censored instances

`share_of_censored_predicted_below_bound` covers that last case. A censored
instance takes at least its bound, so a shorter prediction contradicts the data.

A model that ranks perfectly but predicts every runtime three times too short
scores 1.0 on the first and near 0 on the second.
"""

from __future__ import annotations

import numpy as np
from lifelines.utils import concordance_index
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def concordance(
    true_durations: np.ndarray,
    predicted_durations: np.ndarray,
    event_observed: np.ndarray,
) -> float:
    """Concordance index over all instances, censored included.

    lifelines: bigger means longer. An AFT model predicts the duration, so predictions go in unchanged.
    """
    return float(
        concordance_index(true_durations, predicted_durations, event_observed=event_observed)
    )


def solved_only_metrics(
    true_durations: np.ndarray,
    predicted_durations: np.ndarray,
    event_observed: np.ndarray,
    runtime_floor_sec: float,
) -> dict[str, float]:
    """Errors on the instances whose runtime is actually known."""
    solved = event_observed.astype(bool)
    if solved.sum() < 2:
        return {
            "concordance_solved": float("nan"),
            "spearman_solved": float("nan"),
            "rmse_log10_solved": float("nan"),
        }

    true_solved = true_durations[solved]
    predicted_solved = predicted_durations[solved]

    # Runtimes span orders of magnitude, so the error is relative: 10x out on a
    # 1s instance is the same miss as 10x out on a 100s one.
    log_true = np.log10(np.clip(true_solved, runtime_floor_sec, None))
    log_predicted = np.log10(np.clip(predicted_solved, runtime_floor_sec, None))

    correlation, _ = spearmanr(true_solved, predicted_solved)

    return {
        "concordance_solved": float(
            concordance_index(true_solved, predicted_solved, event_observed=np.ones(solved.sum()))
        ),
        "spearman_solved": float(correlation),
        "rmse_log10_solved": float(np.sqrt(np.mean((log_predicted - log_true) ** 2))),
    }


def censoring_metrics(
    predicted_durations: np.ndarray,
    lower_bounds: np.ndarray,
    event_observed: np.ndarray,
    time_budget_sec: float,
) -> dict[str, float]:
    censored = ~event_observed.astype(bool)

    if censored.sum() == 0:
        share_below = float("nan")
    else:
        # A censored instance takes at least its lower bound, so a shorter
        # prediction contradicts the data.
        share_below = float(
            (predicted_durations[censored] < lower_bounds[censored]).mean()
        )

    # Does the model rank the censodres instances with not known runtime above the rest? Reads
    # only their order, so it separates what the model knows from whether it is
    # calibrated.
    if censored.all() or not censored.any():
        ranking_auc = float("nan")
    else:
        ranking_auc = float(roc_auc_score(censored, predicted_durations))

    predicted_timeout = predicted_durations >= time_budget_sec
    actual_timeout = censored

    true_positive = float(np.sum(predicted_timeout & actual_timeout))
    false_positive = float(np.sum(predicted_timeout & ~actual_timeout))
    false_negative = float(np.sum(~predicted_timeout & actual_timeout))

    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else float("nan")
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else float("nan")

    return {
        "share_of_censored_predicted_below_bound": share_below,
        "timeout_ranking_auc": ranking_auc,
        "timeout_precision": precision,
        "timeout_recall": recall,
    }


def evaluate_predictions(
    predicted_durations: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    time_budget_sec: float,
    runtime_floor_sec: float,
) -> dict[str, float]:
    """Score predictions against their censoring interval.

    Takes the AFT bounds. An instance is an observed event when its interval is a
    point, meaning when the upper bound is finite.
    """
    event_observed = np.isfinite(upper_bounds)

    metrics = {
        "concordance_all": concordance(lower_bounds, predicted_durations, event_observed),
    }
    metrics.update(
        solved_only_metrics(lower_bounds, predicted_durations, event_observed, runtime_floor_sec)
    )
    metrics.update(
        censoring_metrics(predicted_durations, lower_bounds, event_observed, time_budget_sec)
    )
    metrics["censored_fraction"] = float((~event_observed).mean())
    return metrics


def bootstrap_metrics(
    predicted_durations: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    time_budget_sec: float,
    runtime_floor_sec: float,
    samples: int,
    seed: int,
    confidence: float = 0.95,
) -> dict[str, dict[str, float]]:
    """A percentile interval for every metric, by resampling the test set.

    The protocol reports one held-out split, so there are no folds and no standard deviation to quote. Resampling the test
    instances answers:
    how good is the model and not how good is the split.

    A resample can leave a metric undefined: one that contains no censored
    instance has no timeout recall, and one whose instances are all censored has no
    solved-only error. Such resample contributes nothing to that metric and is
    counted; `defined_samples` says how many of the
    resamples each interval actually has.
    """
    rng = np.random.default_rng(seed)
    count = len(predicted_durations)

    # Seeded from the full sample so that every metric has an entry even if no
    # resample could define it. A caller must
    # find them all, and place a NaN where there was nothing to compute.
    collected: dict[str, list[float]] = {
        name: []
        for name in evaluate_predictions(
            predicted_durations=predicted_durations,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            time_budget_sec=time_budget_sec,
            runtime_floor_sec=runtime_floor_sec,
        )
    }

    for _ in range(samples):
        resample = rng.integers(0, count, size=count)
        try:
            metrics = evaluate_predictions(
                predicted_durations=predicted_durations[resample],
                lower_bounds=lower_bounds[resample],
                upper_bounds=upper_bounds[resample],
                time_budget_sec=time_budget_sec,
                runtime_floor_sec=runtime_floor_sec,
            )
        except ZeroDivisionError:
            # lifelines raises this when a resample holds no comparable pair at
            # all. E.g. every instance censored at the same bound. There is no
            # concordance to compute.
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
