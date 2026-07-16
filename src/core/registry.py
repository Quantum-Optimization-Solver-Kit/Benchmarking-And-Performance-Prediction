"""Name to plugin, for each of the four kinds.

Registration is a decorator, so adding a plugin does not mean editing a table
here. `plugins/__init__.py` imports every module, and that import is what
registers them.
"""

from __future__ import annotations

from typing import Any, Callable, Generic, TypeVar

from core.dataset import Dataset
from core.features import FeatureExtractor
from core.solvers import SolverRunner
from core.tasks import PredictionTask

T = TypeVar("T")


class Registry(Generic[T]):
    """The plugins of one kind that the pipeline knows about."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._plugins: dict[str, type[T]] = {}

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        """Decorator: add a class under `name`.

        The class's own `name` attribute must equal the key.
        """

        def decorate(plugin: type[T]) -> type[T]:
            declared = getattr(plugin, "name", None)
            if declared != name:
                raise ValueError(
                    f"{plugin.__name__} is registered as {self.kind} {name!r} but "
                    f"declares name={declared!r}. They must agree: the config names "
                    f"a plugin by its key, and the run's outputs are named from the "
                    f"attribute."
                )
            if name in self._plugins:
                raise ValueError(
                    f"{self.kind} {name!r} is already registered to "
                    f"{self._plugins[name].__name__}"
                )
            self._plugins[name] = plugin
            return plugin

        return decorate

    def create(self, name: str, params: dict[str, Any] | None = None) -> T:
        """Construct the named plugin with its configured parameters."""
        return self.plugin_class(name)(**(params or {}))

    def plugin_class(self, name: str) -> type[T]:
        """The registered class, without constructing it."""
        if name not in self._plugins:
            raise KeyError(
                f"unknown {self.kind} {name!r}; registered {self.kind}s are "
                f"{', '.join(sorted(self._plugins)) or '(none)'}"
            )
        return self._plugins[name]

    def names(self) -> list[str]:
        return sorted(self._plugins)

    def items(self) -> list[tuple[str, type[T]]]:
        """Every registration, for the conformance test to parameterize over."""
        return sorted(self._plugins.items())


DATASETS: Registry[Dataset] = Registry("dataset")
EXTRACTORS: Registry[FeatureExtractor] = Registry("feature extractor")
SOLVERS: Registry[SolverRunner] = Registry("solver")
TASKS: Registry[PredictionTask] = Registry("prediction task")
