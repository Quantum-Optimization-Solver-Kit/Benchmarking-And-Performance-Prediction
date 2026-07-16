# Plugins

Everything that knows about a specific dataset, solver, or kind of problem lives here.
The stages in `src/stages/` are generic and call into these through the protocols in
`src/core/`.

There are four kinds:

| Kind | Directory | Protocol | Does |
|---|---|---|---|
| Dataset | `datasets/` | `core/dataset.py` | Lists instances and finds their files |
| Feature extractor | `features/` | `core/features.py` | Describes one instance |
| Solver | `solvers/` | `core/solvers.py` | Runs one instance under a time budget |
| Prediction task | `tasks/` | `core/tasks.py` | Says what to predict, fits and scores a model |

## What is here

| Plugin | Kind | What it is |
|---|---|---|
| `miplib2017` | dataset | MIPLIB 2017 instances and their tags |
| `toy_synthetic` | dataset | Generated instances, for tests |
| `mip_hutter` | features | MIP descriptors, via the MIPfeature binary |
| `toy_features` | features | A few numbers read from a toy instance |
| `cplex` | solver | CPLEX through its command line optimizer |
| `gurobi` | solver | Skeleton. Not implemented. |
| `toy_solver` | solver | Sleeps for a time it computes from the instance |
| `runtime_aft` | task | Runtime, as a survival model that handles time limits |

## Adding one

Three steps. Nothing outside these needs to change.

**1. Write the class**, in the directory for its kind, and register it. The registries
are in `src/core/registry.py`: `DATASETS`, `EXTRACTORS`, `SOLVERS`, `TASKS`.

```python
from core.registry import SOLVERS
from core.solvers import Observation, SolverRun, SolverStatus

@SOLVERS.register("my_solver")
class MySolverRunner:
    name = "my_solver"                    # must match the key above
    problem_types = frozenset({"mip"})
    produces = Observation.TERMINAL
    metric_names = ("mip_gap",)

    def preflight(self): ...              # raise if it cannot run
    def describe_version(self): ...
    def solve(self, instance_path, time_budget_sec, threads, log_path, trace_path): ...
```

The class attributes are what the config checks against, so a mismatched experiment is
rejected before it starts.

**2. Import it** in `src/plugins/__init__.py`. That import is what registers it.

**3. Name it in a config:**

```toml
[[solvers]]
plugin = "my_solver"
time_budget_sec = 3600
```

## How a plugin gets its parameters

The keys next to `plugin` are the plugin's parameters.

| Section | Keys go to |
|---|---|
| `[dataset]` | `instances(**selection)` |
| `[features]` | the constructor |
| `[[solvers]]` | the constructor, except `time_budget_sec` and `threads`, which the stage passes to `solve()` |
| `[[tasks]]` | the task's methods, as a `params` dict |

## Examples to copy

- The `toy_*` files are small, complete implementations of their protocol.
- `solvers/gurobi.py` is a solver that is to be implemented.
- Each protocol in `src/core/` documents what an implementation must guarantee.

`tests/test_conformance.py` runs over every registered plugin, so a new one is checked
as soon as it is imported. Run it with `make test`.
