# Experiments

One file is one experiment. Every parameter that changes what an experiment does lives
here: which instances, which explanatory-variables, which solvers, how long they get until forced termination, and how the
model is fitted. Code in `scripts/` and `src/` reads these values but does not set them,
so this is the place to look first and the place to change.

Pick one with `EXPERIMENT=`:

```bash
make all EXPERIMENT=experiments/toy.toml
```

## The configs
`toy.toml` | Synthetic data and a fake solver. Runs in seconds, needs no CPLEX.

`mip-cplex-runtime.toml` | The real experiment: CPLEX on all of MIPLIB 2017.

`mip-cplex-runtime-smoke.toml` | A vertical slice of mip-cplex-runtime.toml experiment.

## Sections
`[experiment]` | The name, and the problem type the pieces must agree on

`[dataset]` | Which instances to run on

`[features]` | explanatory-variables

`[[solvers]]` | Which solver to run, and its time budget

`[[tasks]]` | What to predict, and how the model is fitted and scored

`[run]` | Shard count and parallelism


`[[solvers]]` and `[[tasks]]` are arrays, so one experiment can cover several. Restrict
a run to one with `SOLVER=` or `TASK=`.

In every section, `plugin = "..."` names the plugin. The other keys are that plugin's
parameters, and they are passed to it directly:

```toml
[features]
plugin = "mip_hutter"
probe_time_limit_sec = 5    # a parameter of mip_hutter
timeout_sec = 120           # a parameter of mip_hutter
```

See [`../src/plugins/README.md`](../src/plugins/README.md) for what is available.

## Inheriting from another config

`extends` copies another config and overrides it section by section. This is how the
smoke config stays in step with the real one:

```toml
extends = "mip-cplex-runtime.toml"

[dataset]
limit = 20

[[solvers]]
plugin = "cplex"
time_budget_sec = 60
```

## Validation

`src/core/config.py` loads and checks a config before a run directory is created. It
rejects unknown plugins, pieces that disagree about the problem type, a prediction task
that no solver produces data for, and plugins that cannot run, for example a solver
whose binary is missing.

The config that a run used is copied into `results/<RUN_ID>/config.toml`.
