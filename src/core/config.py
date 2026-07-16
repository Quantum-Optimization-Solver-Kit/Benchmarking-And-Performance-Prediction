"""A TOML file to a validated experiment, with every plugin built.

This is the only place the wiring between plugins exists, so it is the only place
it can be checked. It checks, in order:

1. every named plugin exists;
2. the dataset's problem type is one every extractor and solver handles;
3. some solver produces what each task requires;
4. `precheck()` passes on every plugin.

All of it runs before any results directory exists, so a bad experiment costs
nothing.

Stages 4 and 5 also check their budget against the run manifest. That is not here,
because it compares a config against another run's record. See
`core.manifest.require_agreement`.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.dataset import Dataset
from core.features import FeatureExtractor
from core.problem import validate_problem_type
from core.registry import DATASETS, EXTRACTORS, SOLVERS, TASKS
from core.solvers import SolverRunner
from core.tasks import PredictionTask
from core.toml_writer import dump_toml

# Sections whose contents are a plugin name plus that plugin's own parameters.
# 'plugin' is the key that names it; everything else in the section is passed to
# the plugin's constructor or carried as task params.
PLUGIN_KEY = "plugin"


@dataclass(frozen=True)
class PluginConfig:
    """One plugin, named and parameterized."""

    plugin: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunConfig:
    """Machine settings, not part of the experiment.

    Still recorded: too many parallel solves contend and inflate the runtimes
    being measured.
    """

    num_shards: int = 8
    max_parallel: int = 4


@dataclass(frozen=True)
class ExperimentConfig:
    """A validated experiment, with every plugin already constructed."""

    name: str
    problem_type: str
    source_path: Path
    # The merged document, after `extends` is resolved.
    document: dict[str, Any]

    dataset: Dataset
    dataset_selection: dict[str, Any]
    extractor: FeatureExtractor
    solvers: dict[str, SolverRunner]
    solver_params: dict[str, dict[str, Any]]
    tasks: dict[str, PredictionTask]
    task_params: dict[str, dict[str, Any]]
    run: RunConfig

    @property
    def resolved_toml(self) -> str:
        """The resolved config, as the text copied into the run directory."""
        return dump_toml(self.document)

    def time_budget_sec(self, solver: str) -> float:
        """The budget declared under a solver.

        Stages 4 and 5 read it from the run manifest instead, since what matters
        to them is the budget that was actually enforced.
        """
        return float(self.solver_params[solver]["time_budget_sec"])


def _merge_section(base: Any, override: Any) -> Any:
    """Per-section merge, for `extends`.

    Tables merge key by key. Arrays of tables merge by plugin name, so a config
    can override one key of one solver without restating the rest. Anything else
    is replaced.
    """
    if isinstance(base, dict) and isinstance(override, dict):
        merged = dict(base)
        for key, value in override.items():
            merged[key] = _merge_section(base.get(key), value) if key in base else value
        return merged

    if (
        isinstance(base, list)
        and isinstance(override, list)
        and all(isinstance(item, dict) and PLUGIN_KEY in item for item in base + override)
    ):
        by_name = {item[PLUGIN_KEY]: dict(item) for item in base}
        for item in override:
            name = item[PLUGIN_KEY]
            by_name[name] = _merge_section(by_name.get(name, {}), item)
        return list(by_name.values())

    return override


def load_toml(path: Path, _seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Read a config, resolving `extends` against the file's own directory."""
    path = path.resolve()
    if path in _seen:
        chain = " -> ".join(p.name for p in (*_seen, path))
        raise ValueError(f"`extends` forms a cycle: {chain}")
    if not path.is_file():
        raise FileNotFoundError(f"no such experiment config: {path}")

    document = tomllib.loads(path.read_text())

    parent_name = document.pop("extends", None)
    if parent_name is None:
        return document

    parent = load_toml(path.parent / parent_name, (*_seen, path))
    return _merge_section(parent, document)


def _split_plugin(section: dict[str, Any], where: str) -> PluginConfig:
    if PLUGIN_KEY not in section:
        raise ValueError(f"[{where}] has no `plugin` key naming which plugin to use")
    params = {key: value for key, value in section.items() if key != PLUGIN_KEY}
    return PluginConfig(plugin=section[PLUGIN_KEY], params=params)


def _check_problem_type(
    problem_type: str, plugin: Any, kind: str
) -> None:
    declared = getattr(plugin, "problem_types")
    if problem_type not in declared:
        raise ValueError(
            f"{kind} {plugin.name!r} handles {', '.join(sorted(declared))}, but this "
            f"experiment's problem type is {problem_type!r}. Nothing it produced "
            f"would describe these instances."
        )


def load_experiment(path: Path) -> ExperimentConfig:
    """Load, resolve and validate. Raises rather than return a broken experiment."""
    # Imported here, not at module scope, so core does not depend on plugins.
    # The import is what fills the registries.
    import plugins

    path = Path(path).resolve()
    document = load_toml(path)

    experiment = document.get("experiment", {})
    if "name" not in experiment:
        raise ValueError("[experiment] has no `name`")
    problem_type = validate_problem_type(experiment.get("problem_type", ""))

    dataset_config = _split_plugin(document.get("dataset", {}), "dataset")
    dataset = DATASETS.create(dataset_config.plugin, {})
    if dataset.problem_type != problem_type:
        raise ValueError(
            f"dataset {dataset.name!r} holds {dataset.problem_type!r} instances, but "
            f"this experiment declares problem_type = {problem_type!r}."
        )

    extractor_config = _split_plugin(document.get("features", {}), "features")
    extractor = EXTRACTORS.create(extractor_config.plugin, extractor_config.params)
    _check_problem_type(problem_type, extractor, "feature extractor")

    solver_sections = document.get("solvers", [])
    if not solver_sections:
        raise ValueError("no [[solvers]] declared; there would be no label to predict")

    solvers: dict[str, SolverRunner] = {}
    solver_params: dict[str, dict[str, Any]] = {}
    for section in solver_sections:
        config = _split_plugin(section, "solvers")
        if "time_budget_sec" not in config.params:
            raise ValueError(
                f"[[solvers]] {config.plugin!r} declares no `time_budget_sec`. It is "
                f"the uniform cut-off that censors, so a run without one has no "
                f"defined censoring."
            )
        constructor_params = {
            key: value
            for key, value in config.params.items()
            if key not in {"time_budget_sec", "threads"}
        }
        solver = SOLVERS.create(config.plugin, constructor_params)
        _check_problem_type(problem_type, solver, "solver")
        solvers[config.plugin] = solver
        solver_params[config.plugin] = config.params

    task_sections = document.get("tasks", [])
    if not task_sections:
        raise ValueError("no [[tasks]] declared; there would be nothing to predict")

    produced = {solver.produces for solver in solvers.values()}
    tasks: dict[str, PredictionTask] = {}
    task_params: dict[str, dict[str, Any]] = {}
    for section in task_sections:
        config = _split_plugin(section, "tasks")
        task = TASKS.create(config.plugin, {})
        if task.requires not in produced:
            raise ValueError(
                f"task {task.name!r} consumes {task.requires.value} observations, but "
                f"the declared solvers produce "
                f"{', '.join(sorted(observation.value for observation in produced))}. "
                f"There would be nothing for it to learn from."
            )
        tasks[config.plugin] = task
        task_params[config.plugin] = config.params

    # Last, because these are the slow checks: a licence probe, a walk over a
    # thousand instances. The dataset is asked whether its data is there, the rest whether they run.
    dataset.ensure_available()
    for plugin in (extractor, *solvers.values()):
        plugin.precheck()

    run_section = document.get("run", {})
    return ExperimentConfig(
        name=experiment["name"],
        problem_type=problem_type,
        source_path=path,
        document=document,
        dataset=dataset,
        dataset_selection=dataset_config.params,
        extractor=extractor,
        solvers=solvers,
        solver_params=solver_params,
        tasks=tasks,
        task_params=task_params,
        run=RunConfig(
            num_shards=int(run_section.get("num_shards", RunConfig.num_shards)),
            max_parallel=int(run_section.get("max_parallel", RunConfig.max_parallel)),
        ),
    )
