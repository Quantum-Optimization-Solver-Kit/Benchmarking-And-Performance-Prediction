"""Stage 3: measure solver runtime on one shard of the instances.

Produces the label the experiment predicts, so the measurement conditions are part
of the result:

* Each solve gets a fixed thread count (one, by default).
* Instances within a shard run one after another. Parallelism is the shell running
  several shards.
* A failed run is still recorded with the status explaining it.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from core.config import load_experiment
from core.layout import RunLayout
from core.sharding import select_shard, shard_output_path
from core.solvers import Observation, run_columns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--solver", required=True)
    parser.add_argument("--shard-id", required=True, type=int)
    parser.add_argument("--num-shards", required=True, type=int)
    arguments = parser.parse_args()

    config = load_experiment(arguments.config)
    layout = RunLayout(arguments.run_dir)

    if arguments.solver not in config.solvers:
        sys.exit(
            f"ERROR: solver '{arguments.solver}' is not declared by "
            f"{config.source_path}. It declares: {', '.join(sorted(config.solvers))}."
        )

    solver = config.solvers[arguments.solver]
    params = config.solver_params[arguments.solver]
    time_budget_sec = config.time_budget_sec(arguments.solver)
    threads = int(params.get("threads", 1))

    all_instances = pd.read_csv(layout.instances)["instance"].tolist()
    shard_instances = select_shard(
        all_instances, arguments.shard_id, arguments.num_shards
    )

    logs_dir = layout.solver_logs_dir(solver.name)
    logs_dir.mkdir(parents=True, exist_ok=True)
    traces_dir = layout.solver_traces_dir(solver.name)
    if solver.produces is Observation.TRACE:
        traces_dir.mkdir(parents=True, exist_ok=True)

    output_part = shard_output_path(layout.runs(solver.name), arguments.shard_id)
    output_part.parent.mkdir(parents=True, exist_ok=True)

    # From the solver's declaration, not from the keys the first row carried.
    columns = run_columns(solver.metric_names)

    with output_part.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()

        for position, instance_name in enumerate(shard_instances, start=1):
            run = solver.solve(
                instance_path=config.dataset.instance_path(instance_name),
                time_budget_sec=time_budget_sec,
                threads=threads,
                log_path=logs_dir / f"{instance_name}.log",
                trace_path=(
                    traces_dir / f"{instance_name}.csv"
                    if solver.produces is Observation.TRACE
                    else None
                ),
            )
            run = replace(
                run,
                log_path=layout.relative_to_run(Path(run.log_path)),
                trace_path=(
                    layout.relative_to_run(Path(run.trace_path))
                    if run.trace_path
                    else None
                ),
            )

            writer.writerow(run.to_row(solver.metric_names))
            handle.flush()

            print(
                f"shard {arguments.shard_id} "
                f"[{position}/{len(shard_instances)}] {instance_name}: "
                f"{run.status.value} in {run.wall_runtime_sec:.1f}s"
                f"{' (censored)' if run.censored else ''}",
                file=sys.stderr,
            )

    print(
        f"shard {arguments.shard_id}/{arguments.num_shards}: "
        f"{len(shard_instances)} instances solved with {solver.name}"
    )


if __name__ == "__main__":
    main()
