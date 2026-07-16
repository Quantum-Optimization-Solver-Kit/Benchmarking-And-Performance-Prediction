"""Gurobi. Not implemented; this file marks where it goes.

See README.md for what implementing a solver involves. OPEN TODO.
"""

from __future__ import annotations

from pathlib import Path

from core.registry import SOLVERS
from core.solvers import Observation, SolverRun

NOT_IMPLEMENTED_MESSAGE = (
    "The Gurobi runner is not implemented. See the module docstring in "
    "src/plugins/solvers/gurobi.py for what implementing it involves."
)


@SOLVERS.register("gurobi")
class GurobiRunner:
    name = "gurobi"
    problem_types = frozenset({"mip"})
    produces = Observation.TERMINAL
    metric_names = ("mip_gap", "node_count")

    def precheck(self) -> None:
        raise NotImplementedError(NOT_IMPLEMENTED_MESSAGE)

    def describe_version(self) -> dict[str, str]:
        return {}

    def solve(
        self,
        instance_path: Path,
        time_budget_sec: float,
        threads: int,
        log_path: Path,
        trace_path: Path | None,
    ) -> SolverRun:
        raise NotImplementedError(NOT_IMPLEMENTED_MESSAGE)
