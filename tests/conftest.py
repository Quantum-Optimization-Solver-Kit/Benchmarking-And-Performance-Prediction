"""Shared fixtures.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


@pytest.fixture
def isolated_registries():
    from core.registry import DATASETS, EXTRACTORS, SOLVERS, TASKS

    registries = (DATASETS, EXTRACTORS, SOLVERS, TASKS)
    saved = [dict(registry._plugins) for registry in registries]
    try:
        yield registries
    finally:
        for registry, plugins in zip(registries, saved):
            registry._plugins.clear()
            registry._plugins.update(plugins)
