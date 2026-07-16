"""A solver that sleeps for a time it computes, and censors past the budget.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from core.registry import SOLVERS
from core.solvers import Observation, SolverRun, SolverStatus


@SOLVERS.register("toy_solver")
class ToySolverRunner:
    """Sleep for a deterministic time derived from the instance."""

    name = "toy_solver"
    problem_types = frozenset({"toy"})
    produces = Observation.TERMINAL
    metric_names = ("difficulty_score", "iterations")

    def __init__(self, time_scale: float = 0.01) -> None:
        self.time_scale = time_scale

    def precheck(self) -> None:
        """Nothing to check: this solver is pure Python and always available."""

    def describe_version(self) -> dict[str, str]:
        return {"toy_solver": "1"}

    def _intended_runtime_sec(self, payload: dict) -> float:
        """What this instance takes.

        Learnable by construction: runtime rises with size and hardness. The jitter is
        seeded from the instance name, so it is noise across instances but reproducible
        across runs.
        """
        digest = hashlib.sha256(payload["name"].encode()).digest()
        jitter = 0.9 + 0.2 * (digest[3] / 255.0)
        return payload["size"] * (1.0 + 8.0 * payload["hardness"]) * self.time_scale * jitter

    def solve(
        self,
        instance_path: Path,
        time_budget_sec: float,
        threads: int,
        log_path: Path,
        trace_path: Path | None,
    ) -> SolverRun:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()

        try:
            payload = json.loads(instance_path.read_text())
        except (OSError, json.JSONDecodeError) as error:
            log_path.write_text(f"[toy] could not read the instance: {error}\n")
            return SolverRun(
                instance=instance_path.name,
                solver=self.name,
                status=SolverStatus.ERROR,
                censored=False,
                wall_runtime_sec=time.perf_counter() - start,
                time_budget_sec=time_budget_sec,
                solver_reported_time_sec=None,
                metrics={},
                trace_path=None,
                log_path=str(log_path),
            )

        intended = self._intended_runtime_sec(payload)

        # Stops at the budget and reports why, as a real solver does.
        if intended >= time_budget_sec:
            time.sleep(time_budget_sec)
            status = SolverStatus.TIME_LIMIT
        else:
            time.sleep(intended)
            status = SolverStatus.OPTIMAL

        wall_runtime = time.perf_counter() - start
        log_path.write_text(
            f"[toy] instance={payload['name']} size={payload['size']} "
            f"hardness={payload['hardness']:.3f}\n"
            f"[toy] budget={time_budget_sec:g}s threads={threads}\n"
            f"[toy] stopped: {status.value}\n"
        )

        return SolverRun(
            instance=instance_path.name,
            solver=self.name,
            status=status,
            censored=status.is_censored,
            wall_runtime_sec=wall_runtime,
            time_budget_sec=time_budget_sec,
            solver_reported_time_sec=min(intended, time_budget_sec),
            metrics={
                "difficulty_score": payload["hardness"],
                "iterations": float(payload["size"]),
            },
            trace_path=None,
            log_path=str(log_path),
        )
