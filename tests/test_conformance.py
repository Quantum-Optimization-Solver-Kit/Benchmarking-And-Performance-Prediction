"""Every registered plugin, against the contract it claims to implement.
"""

from __future__ import annotations

import pytest

import plugins
from core.dataset import Dataset
from core.features import FeatureExtractor
from core.problem import KNOWN_PROBLEM_TYPES
from core.registry import DATASETS, EXTRACTORS, SOLVERS, TASKS
from core.solvers import Observation, SolverRunner
from core.tasks import PredictionTask


def registered(registry):
    return [pytest.param(name, plugin, id=name) for name, plugin in registry.items()]


@pytest.mark.parametrize(
    "registry",
    [DATASETS, EXTRACTORS, SOLVERS, TASKS],
    ids=lambda registry: registry.kind,
)
def test_registry_is_not_empty(registry):
    assert registry.names(), f"no {registry.kind} is registered"


@pytest.mark.parametrize(
    ("name", "plugin"),
    [
        param
        for registry in (DATASETS, EXTRACTORS, SOLVERS, TASKS)
        for param in registered(registry)
    ],
)
def test_declared_name_matches_registry_key(name, plugin):
    assert plugin.name == name


@pytest.mark.parametrize(("name", "plugin"), registered(DATASETS))
def test_dataset_conforms(name, plugin):
    assert isinstance(plugin(), Dataset)
    assert plugin.problem_type in KNOWN_PROBLEM_TYPES


@pytest.mark.parametrize(("name", "plugin"), registered(EXTRACTORS))
def test_extractor_conforms(name, plugin):
    instance = plugin()
    assert isinstance(instance, FeatureExtractor)

    assert plugin.problem_types, f"{name} declares no problem types"
    assert plugin.problem_types <= KNOWN_PROBLEM_TYPES

    assert plugin.missing_sentinel is None or isinstance(
        plugin.missing_sentinel, float
    )
    assert isinstance(plugin.categorical_columns, frozenset)

    spec = instance.spec()
    assert spec.name == name
    assert spec.missing_sentinel == plugin.missing_sentinel
    assert spec.categorical_columns == plugin.categorical_columns


@pytest.mark.parametrize(("name", "plugin"), registered(EXTRACTORS))
def test_extractor_parameters_reconstruct_it(name, plugin):
    original = plugin()
    rebuilt = plugin(**original.parameters())
    assert rebuilt.parameters() == original.parameters()


@pytest.mark.parametrize(("name", "plugin"), registered(SOLVERS))
def test_solver_conforms(name, plugin):
    assert isinstance(plugin(), SolverRunner)

    assert plugin.problem_types, f"{name} declares no problem types"
    assert plugin.problem_types <= KNOWN_PROBLEM_TYPES
    assert isinstance(plugin.produces, Observation)
    assert isinstance(plugin.metric_names, tuple)
    assert all(isinstance(metric, str) for metric in plugin.metric_names)


@pytest.mark.parametrize(("name", "plugin"), registered(TASKS))
def test_task_conforms(name, plugin):
    instance = plugin()
    assert isinstance(instance, PredictionTask)
    assert isinstance(plugin.requires, Observation)
    assert instance.target_columns(), f"{name} declares no target columns"

    reported = {metric for metric, _ in instance.reported_metrics()}
    assert set(instance.overfitting_check()) <= reported
