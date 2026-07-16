"""CPLEX behind the SolverRunner contract.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import time
from pathlib import Path

from core.registry import SOLVERS
from core.solvers import Observation, SolverRun, SolverStatus


# Names only the outcomes that say something true about the instance.
STATUS_PATTERNS: list[tuple[re.Pattern[str], SolverStatus]] = [
    (re.compile(r"MIP - Integer optimal"), SolverStatus.OPTIMAL),
    (re.compile(r"MIP - Integer infeasible"), SolverStatus.INFEASIBLE_PROVEN),
    (re.compile(r"MIP - Time limit exceeded"), SolverStatus.TIME_LIMIT),
    # Presolve can settle the question before the MIP search ever starts.
    (re.compile(r"Problem is infeasible"), SolverStatus.INFEASIBLE_PROVEN),
    (re.compile(r"Infeasibility (row|column)"), SolverStatus.INFEASIBLE_PROVEN),
]

# "Solution time =    0.73 sec.  Iterations = 16063  Nodes = 280 (37805)"
SOLUTION_TIME_PATTERN = re.compile(r"Solution time =\s*([\d.]+)\s*sec")
NODE_COUNT_PATTERN = re.compile(r"Nodes = (\d+)")
# "Current MIP best bound = -4.8152e+03 (gap = 31.4876, 0.66%)"
GAP_PATTERN = re.compile(r"gap = [\d.eE+-]+,\s*([\d.]+)%")


def parse_cplex_log(
    log_text: str,
) -> tuple[SolverStatus, float | None, float | None, int | None]:
    """Recover (status, solver time, relative gap, node count) from a CPLEX log.

    The log is the only trustworthy source for whether the search finished: the wall
    clock cannot tell a solve that completed at 3599.9s from one that was cut off.
    """
    status = SolverStatus.ERROR
    for pattern, candidate in STATUS_PATTERNS:
        if pattern.search(log_text):
            status = candidate
            break

    solution_time_match = SOLUTION_TIME_PATTERN.search(log_text)
    solver_reported_time = float(solution_time_match.group(1)) if solution_time_match else None

    node_count_match = NODE_COUNT_PATTERN.search(log_text)
    node_count = int(node_count_match.group(1)) if node_count_match else None

    gap_match = GAP_PATTERN.search(log_text)
    if gap_match:
        mip_gap = float(gap_match.group(1)) / 100.0
    elif status is SolverStatus.OPTIMAL:
        mip_gap = 0.0
    else:
        mip_gap = None

    return status, solver_reported_time, mip_gap, node_count


@SOLVERS.register("cplex")
class CplexRunner:
    """Solve an instance with the CPLEX interactive optimizer."""

    name = "cplex"
    problem_types = frozenset({"mip"})
    produces = Observation.TERMINAL
    # Declared here so the runs.csv header is identical across every shard.
    metric_names = ("mip_gap", "node_count")

    # Added to the solver's own budget to allow for start-up and model reading. If the
    # hard timeout fires, CPLEX ignored its time limit.
    HARD_TIMEOUT_MARGIN_SEC = 300

    def precheck(self) -> None:
        if shutil.which("cplex") is None:
            raise FileNotFoundError(
                "The `cplex` binary is not on PATH. The solver stage and the "
                "MIPfeature calculator both need it; see vendor/README.md."
            )

    def describe_version(self) -> dict[str, str]:
        # The same probe the mip_hutter extractor uses: both plugins depend on which
        # CPLEX is on PATH, so they must be the same.
        from plugins.features.mip_hutter import cplex_version

        version = cplex_version()
        return {"cplex_version": version} if version else {}

    def solve(
        self,
        instance_path: Path,
        time_budget_sec: float,
        threads: int,
        log_path: Path,
        trace_path: Path | None,
    ) -> SolverRun:
        command = [
            "cplex",
            "-c",
            f"read {instance_path}",
            f"set timelimit {time_budget_sec}",
            f"set threads {threads}",
            "optimize",
            "quit",
        ]

        log_path.parent.mkdir(parents=True, exist_ok=True)
        hard_timeout = time_budget_sec + self.HARD_TIMEOUT_MARGIN_SEC

        start = time.perf_counter()
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=hard_timeout,
                check=False,
            )
            wall_runtime = time.perf_counter() - start
            log_text = completed.stdout + completed.stderr
        except subprocess.TimeoutExpired as expired:
            wall_runtime = time.perf_counter() - start
            log_text = (expired.stdout or "") if isinstance(expired.stdout, str) else ""
            log_text += (
                f"\n[harness] killed after {hard_timeout:.0f}s: "
                f"CPLEX overran its own {time_budget_sec:.0f}s time limit.\n"
            )
            log_path.write_text(log_text)
            return SolverRun(
                instance=instance_path.name,
                solver=self.name,
                status=SolverStatus.TIME_LIMIT,
                censored=True,
                wall_runtime_sec=wall_runtime,
                time_budget_sec=time_budget_sec,
                solver_reported_time_sec=None,
                metrics={},
                trace_path=None,
                log_path=str(log_path),
            )

        log_path.write_text(log_text)

        status, solver_reported_time, mip_gap, node_count = parse_cplex_log(log_text)

        # A metric CPLEX did not report is absent, not zero: the stage writes an empty
        # cell.
        metrics: dict[str, float] = {}
        if mip_gap is not None:
            metrics["mip_gap"] = mip_gap
        if node_count is not None:
            metrics["node_count"] = float(node_count)

        return SolverRun(
            instance=instance_path.name,
            solver=self.name,
            status=status,
            censored=status.is_censored,
            wall_runtime_sec=wall_runtime,
            time_budget_sec=time_budget_sec,
            solver_reported_time_sec=solver_reported_time,
            metrics=metrics,
            trace_path=None,
            log_path=str(log_path),
        )
