"""Raw extractor output to model columns.

Training and prediction must describe an instance the same way for inference. A model given
different columns than it was fitted on does not fail, so it must match.

Training (stage 4a) encodes, then deletes columns that are constant or never
computed across the training instances.

Prediction (stage 6) calls `align_to_model`, which encodes one row and reindexes
it onto the model's `feature_names`. It does not delete: one row makes every
column constant. Reindexing inherits the training deleting instead, drops accordingly and fixes the order.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from core.features import ExtractorSpec

# to not include features: identifiers, bookkeeping, or the label.
NON_FEATURE_COLUMNS = frozenset(
    {
        "instance",
        "solver",
        "status",
        "censored",
        "log_path",
        "trace_path",
        "wall_runtime_sec",
        "solver_reported_time_sec",
        "time_budget_sec",
        "difficulty",
        "is_infeasible",
        "is_benchmark",
        "size_bytes",
    }
)


def one_hot_prefix(column: str) -> str:
    """How a one-hot column is named: `probtype` gives `probtype_1`, `probtype_2`.

    Defined here because the encoder and the reindex must agree on it.
    """
    return f"{column}_"


def is_feature_column(name: str, target_columns: frozenset[str] | set[str]) -> bool:
    """Whether a model-matrix column is a feature.

    Takes the task's target columns so they are excluded by name. Otherwise a
    target would be treated as a feature and trained on.
    """
    return name not in NON_FEATURE_COLUMNS and name not in target_columns


def encode_raw_features(raw: pd.DataFrame, spec: ExtractorSpec) -> pd.DataFrame:
    """Sentinel to NaN, then one-hot the categoricals. Does not prune.

    The order matters. The sentinel becomes NaN before anything measures how much
    a column varies, otherwise an all-sentinel column looks like a constant and a
    part-sentinel one looks more varied than it is.
    """
    encoded = raw.copy()

    numeric_columns = [name for name in encoded.columns if name != "instance"]
    for name in numeric_columns:
        encoded[name] = pd.to_numeric(encoded[name], errors="coerce")

    # The sentinel marks the absence of a number, not a small one.
    if spec.missing_sentinel is not None:
        encoded[numeric_columns] = encoded[numeric_columns].replace(
            spec.missing_sentinel, np.nan
        )

    # A category is not a magnitude. Left as an integer, the tree would split
    # on an ordering that does not exist.
    for column in sorted(spec.categorical_columns):
        if column not in encoded.columns:
            continue
        codes = encoded.pop(column).astype("Int64")
        dummies = pd.get_dummies(codes, prefix=column, dtype=float)
        encoded = pd.concat([encoded, dummies], axis=1)

    return encoded


@dataclass(frozen=True)
class AlignedFeatures:
    """The model's feature vector"""

    frame: pd.DataFrame
    extractor_name: str
    uncomputed_features: list[str] = field(default_factory=list)
    unknown_features: list[str] = field(default_factory=list)
    unseen_categorical_levels: dict[str, str] = field(default_factory=dict)

    @property
    def concerns(self) -> list[str]:
        messages: list[str] = []

        if self.uncomputed_features:
            messages.append(
                f"{len(self.uncomputed_features)} feature(s) came back missing and are "
                f"being treated as such, though the model was trained on them: "
                f"{', '.join(self.uncomputed_features)}"
            )
        if self.unknown_features:
            messages.append(
                f"{len(self.unknown_features)} feature(s) the model expects were not "
                f"produced by the '{self.extractor_name}' extractor at all: it, or "
                f"something it depends on, may have changed since the model was "
                f"trained: {', '.join(self.unknown_features)}"
            )
        for column, level in self.unseen_categorical_levels.items():
            messages.append(
                f"{column} {level} never occurred in the training set, so every "
                f"{column} column is zero: this instance is a kind of problem the "
                f"model has not seen"
            )
        return messages


def align_to_model(
    raw_row: dict[str, str], spec: ExtractorSpec, feature_names: list[str]
) -> AlignedFeatures:
    """One raw row to the frame the model was fitted on.

    Takes `feature_names` from the model, which lists its columns in order.
    """
    candidate = {
        name: value
        for name, value in raw_row.items()
        if name not in NON_FEATURE_COLUMNS
    }

    encoded = encode_raw_features(pd.DataFrame([candidate]), spec)

    # One row produces one dummy per categorical, its own level, so the model's
    # other levels are missing from `encoded`. They are zeros, not missing data:
    # Filling them in here also keeps them from being reported as columns the extractor failed to produce.

    unseen: dict[str, str] = {}
    categorical_columns: set[str] = set()
    for column in sorted(spec.categorical_columns):
        prefix = one_hot_prefix(column)
        expected = [name for name in feature_names if name.startswith(prefix)]
        if not expected:
            continue
        categorical_columns.update(expected)

        produced = [name for name in encoded.columns if name.startswith(prefix)]
        for name in expected:
            encoded[name] = 0.0
        for name in produced:
            if name in expected:
                encoded[name] = 1.0
            else:
                unseen[column] = name.removeprefix(prefix)

    # The reindex inherits the training pruning: a column dropped then is not in
    # feature_names, so it is dropped here as well.
    frame = encoded.reindex(columns=feature_names)

    # Two separate findings: a feature the extractor could not compute, and one it
    # does not emit at all. A dummy is neither, since it is derived rather than
    # extracted, so it counts as neither.
    uncomputed = [
        name
        for name in feature_names
        if name in encoded.columns
        and name not in categorical_columns
        and bool(frame[name].isna().iloc[0])
    ]
    unknown = [
        name
        for name in feature_names
        if name not in encoded.columns and name not in categorical_columns
    ]

    return AlignedFeatures(
        frame=frame,
        extractor_name=spec.name,
        uncomputed_features=uncomputed,
        unknown_features=unknown,
        unseen_categorical_levels=unseen,
    )
