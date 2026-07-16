"""How an instance is described.

An extractor is built with its parameters, so `extract()` takes only an instance.
This keeps the extractor and its parameters one serializable thing, which a
trained model records so inference can rebuild the same extractor.

`missing_sentinel` and `categorical_columns` are declared here so the ML stage can
encode features without knowing which extractor produced them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Protocol, runtime_checkable


class FailureReason(str, Enum):
    """Why an instance produced no feature row."""

    TIMEOUT = "timeout"
    BINARY_FAILED = "binary_failed"
    CONVERSION_FAILED = "conversion_failed"
    PARSE_ERROR = "parse_error"
    UNSUPPORTED_FORMAT = "unsupported_format"


@dataclass(frozen=True)
class ExtractionFailure:
    """An instance the extractor could not describe, and why.

    Recorded rather than dropped: which instances a feature stage lost decides
    what the model can be trained on.
    """

    instance: str
    reason: FailureReason
    detail: str


@dataclass(frozen=True)
class ExtractorSpec:
    """An extractor's encoding rules, without the extractor.

    Separate from the plugin so the encoding can be run and tested without
    building a binary-backed extractor.
    """

    name: str
    missing_sentinel: float | None
    categorical_columns: frozenset[str] = field(default_factory=frozenset)


@runtime_checkable
class FeatureExtractor(Protocol):
    """Describe one instance, before it is solved."""

    # Must equal the name it is registered under.
    name: str
    # Checked against the dataset's problem type when the config loads.
    problem_types: frozenset[str]
    # What this extractor prints for a feature it could not compute.
    missing_sentinel: float | None
    # Category codes, one-hot encoded later rather than split on as magnitudes.
    categorical_columns: frozenset[str]

    def precheck(self) -> None:
        """Raise if this extractor cannot run: binary missing, licence invalid."""
        ...

    def describe_version(self) -> dict[str, str]:
        """What identifies the build that produced these descriptors.

        Decides whether two runs' feature columns mean the same thing.
        """
        ...

    def parameters(self) -> dict[str, object]:
        """The parameters this was built with.

        A model records these so inference can rebuild the same extractor.
        Probing a new instance for a different number of seconds than the
        training instances gives the model different variables under the same
        column names, with no error to show for it.
        """
        ...

    def spec(self) -> ExtractorSpec:
        """This extractor's encoding rules."""
        ...

    def extract(self, instance_path: Path) -> dict[str, str] | ExtractionFailure:
        """The raw feature row for one instance, or why there isn't one.

        Values stay strings, sentinels included, so the raw CSV matches what the
        extractor printed. The ML stage converts them.
        """
        ...
