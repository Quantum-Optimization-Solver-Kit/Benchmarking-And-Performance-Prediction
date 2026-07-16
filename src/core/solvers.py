"""What a solver must report.

Censoring comes from the solver's termination status. Wall-clock time includes startup and model reading.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol, runtime_checkable


class Observation(str, Enum):
    """What a solver run yields. A task declares which kind it needs."""

    # One end-state: a runtime and why the solver stopped.
    TERMINAL = "terminal"
    # A quality-vs-budget trajectory, written to its own file.
    TRACE = "trace"


class SolverStatus(str, Enum):
    """Why the solver stopped."""

    OPTIMAL = "optimal"
    # The search finished and returned an answer, so this is an observed event.
    INFEASIBLE_PROVEN = "infeasible_proven"
    # Stopped at its own limit, e.g. an iteration budget. Not censored. Only the wall-clock budget censors.
    COMPLETED = "completed"
    TIME_LIMIT = "time_limit"
    ERROR = "error"

    @property
    def is_censored(self) -> bool:
        """True when the run was cut short, so the runtime is only a lower bound.

        A run that died for another reason says the execution broke, not that the
        instance is censored.
        """
        return self is SolverStatus.TIME_LIMIT

    @property
    def is_usable_for_training(self) -> bool:
        """False for ERROR, which says nothing about the instance."""
        return self is not SolverStatus.ERROR


@dataclass(frozen=True)
class TracePoint:
    """One point on a solver's quality-vs-budget trajectory."""

    step: int
    elapsed_sec: float
    quality: float

TRACE_COLUMNS: tuple[str, ...] = ("step", "elapsed_sec", "quality")


@dataclass(frozen=True)
class SolverRun:
    """One solver's attempt at one instance."""

    instance: str
    solver: str
    status: SolverStatus
    censored: bool
    wall_runtime_sec: float
    time_budget_sec: float
    # What the solver claims it spent, excluding startup and model reading.
    solver_reported_time_sec: float | None
    # Solver-specific scalars: mip_gap for CPLEX, maybe an energy for an annealer.
    # The keys allowed are the solver's `metric_names`.
    metrics: dict[str, float]
    # None for a TERMINAL solver. A trace is variable-length, so it goes in its
    # own file rather than a CSV cell.
    trace_path: str | None
    # A plugin sets these to the path it was handed. The stage rewrites them
    # relative to the run directory, so a finished run can move between machines.
    log_path: str

    def to_row(self, metric_names: tuple[str, ...]) -> dict[str, object]:
        """One CSV row, with a `metric_<name>` column per declared metric.

        Takes `metric_names` rather than reading `self.metrics`, because shards
        write separate files.
        """
        row = asdict(self)
        row["status"] = self.status.value
        measured = row.pop("metrics")
        for name in metric_names:
            row[f"metric_{name}"] = measured.get(name)
        return row


def run_columns(metric_names: tuple[str, ...]) -> list[str]:
    """The runs.csv header for a solver that declares `metric_names`."""
    return [
        "instance",
        "solver",
        "status",
        "censored",
        "wall_runtime_sec",
        "time_budget_sec",
        "solver_reported_time_sec",
        "trace_path",
        "log_path",
        *(f"metric_{name}" for name in metric_names),
    ]


@runtime_checkable
class SolverRunner(Protocol):
    """Run one instance under a time budget and report what happened.

    An implementation must:
      * time the whole solve on the wall clock; TODO: allow solver iteration steps.
    """

    name: str
    # Checked against the dataset's problem type when the config loads.
    problem_types: frozenset[str]
    produces: Observation
    # The keys `metrics` may carry. Fixes the CSV header across shards.
    metric_names: tuple[str, ...]

    def precheck(self) -> None:
        """Raise if this solver cannot run: binary missing, licence invalid.

        Called when the config loads, so a bad wiring fails before any
        directory is created.
        """
        ...

    def describe_version(self) -> dict[str, str]:
        """What identifies the build that produced these runs.
        """
        ...

    def solve(
        self,
        instance_path: Path,
        time_budget_sec: float,
        threads: int,
        log_path: Path,
        trace_path: Path | None,
    ) -> SolverRun: ...
