# Benchmarking and performance prediction for optimization solvers

A plug-and-play benchmarking framework. Runs solvers on a corpus of problem instances,
record how they performed and keep the result as a
reproducible dataset.

The benchmarking data is then used for a second purpose: training a model that predicts
what a solver will do with an instance it has never seen, from explanatory-variables computed before
the instance is solved. That turns a benchmark of the instances we ran into an estimate
for the ones we did not.

Solvers, datasets, feature extractors and prediction targets are plugins, declared
by a config file. The experiment set up here is CPLEX runtime on the MIPLIB 2017
instances.

Five stages produce a model, and a sixth uses it:

```
dataset -> features -> runs -> model -> evaluation
                                  |
                                  '-> predict, for a new instance
```

## Requirements

- Python 3.11 or newer
- `pip install -r requirements.txt`
- CPLEX, for the MIP experiment only. See [`vendor/README.md`](vendor/README.md).

## Quick start

The toy experiment runs every stage quickly. It needs no CPLEX and no
data download, so it is the fastest way to check the pipeline works.

```bash
make build                              
make all EXPERIMENT=experiments/toy.toml   # all five stages
```

## Running the real experiment

`make all` runs every stage under one run id. To run them one at a time, export the
config first so that every stage uses the same one:

```bash
export EXPERIMENT=experiments/mip-cplex-runtime.toml

make dataset     # picks the instances and mints the run id
make features    # describes them
make runtimes    # solves them. This is the long one.
make ml          # fits the model
make evaluate    # scores it and draws the figures
```

If `EXPERIMENT` is not set it defaults to `experiments/mip-cplex-runtime.toml`.

Targets are `dataset`, `features`, `runtimes`, `ml`, `evaluate`, `predict`, `all`,
`test` and `experiments`. `make experiments` lists the configs you can pass.

Predict for a single new instance with a trained model:

```bash
make predict INSTANCE=path/to/instance.mps.gz \
             MODEL=results/<RUN_ID>/models/runtime_aft/cplex
```

## Docker

Needs a CPLEX installer in `vendor/`.

```bash
make build
make all EXPERIMENT=experiments/mip-cplex-runtime-smoke.toml
```

The image is x86-64, because CPLEX ships no Linux ARM build. On other hardware it runs
emulated.

## Repository map
`src/core` | Protocols and shared machinery: config, registry, run layout, manifest 

`src/plugins` | Datasets, feature extractors, solvers, prediction tasks

`src/stages` | Command line entry points, one per stage

`src/features` | The feature (explanatory-variables) encoder shared by training and prediction

`src/evaluation` | Metrics and plots

`experiments` | Experiment configs, one file per experiment

`scripts` | Shell wrapper per stage: run ids, directories, sharding

`tools` | The C++ MIPfeature calculator

`vendor` | The CPLEX installer. Not in git.

`data` | Instances. Not in git.

`results` | Output, one directory per run. Not in git.

Each module starts with a docstring explaining what it does. The MIPLIB instances
are not included; `src/plugins/datasets/miplib2017.py` says where to get them, and the
dataset stage prints the same instructions if they are missing.

## Where to look next

- [`experiments/README.md`](experiments/README.md) for how an experiment is configured
- [`src/plugins/README.md`](src/plugins/README.md) for how to add a solver, dataset,
  feature extractor or prediction target
- [`vendor/README.md`](vendor/README.md) for CPLEX setup
