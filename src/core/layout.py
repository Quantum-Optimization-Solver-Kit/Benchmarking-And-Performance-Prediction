"""Every path under `results/<RUN_ID>/`, in one place.

Stages take `--run-dir` and get the rest from here, so no path is spelled out in
a script or an entry point.

Paths are keyed by plugin: `features/<extractor>/`, `runs/<solver>/`,
`models/<task>/<solver>/`. One run can then cover several solvers or tasks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunLayout:
    """The directory one experiment run writes into."""

    run_dir: Path

    @property
    def run_id(self) -> str:
        return self.run_dir.name

    @property
    def manifest(self) -> Path:
        return self.run_dir / "manifest.json"

    @property
    def config(self) -> Path:
        """The resolved experiment config, copied verbatim into the run."""
        return self.run_dir / "config.toml"

    @property
    def dataset_dir(self) -> Path:
        return self.run_dir / "dataset"

    @property
    def instances(self) -> Path:
        return self.dataset_dir / "instances.csv"

    @property
    def dataset_summary(self) -> Path:
        return self.dataset_dir / "summary.json"

    def features_dir(self, extractor: str) -> Path:
        return self.run_dir / "features" / extractor

    def features(self, extractor: str) -> Path:
        return self.features_dir(extractor) / "features.csv"

    def feature_failures(self, extractor: str) -> Path:
        return self.features_dir(extractor) / "failures.csv"

    def features_summary(self, extractor: str) -> Path:
        return self.features_dir(extractor) / "summary.json"

    def runs_dir(self, solver: str) -> Path:
        return self.run_dir / "runs" / solver

    def runs(self, solver: str) -> Path:
        return self.runs_dir(solver) / "runs.csv"

    def solver_logs_dir(self, solver: str) -> Path:
        return self.runs_dir(solver) / "logs"

    def solver_traces_dir(self, solver: str) -> Path:
        """Only written by a solver whose `produces` is TRACE."""
        return self.runs_dir(solver) / "traces"

    def model_dir(self, task: str, solver: str) -> Path:
        return self.run_dir / "models" / task / solver

    def model_matrix(self, task: str, solver: str) -> Path:
        return self.model_dir(task, solver) / "dataset" / "model_matrix.csv"

    def model_matrix_exclusions(self, task: str, solver: str) -> Path:
        return self.model_dir(task, solver) / "dataset" / "exclusions.csv"

    # These take the model directory rather than (task, solver), because stage 6
    # is handed a trained model by path.
    @staticmethod
    def model_manifest(model_dir: Path) -> Path:
        """The self-describing model manifest: extractor, params, feature names."""
        return model_dir / "model" / "model.json"

    @staticmethod
    def model_artifacts_dir(model_dir: Path) -> Path:
        """Where `FittedModel.save` writes. A task may own several artifacts."""
        return model_dir / "model"

    @staticmethod
    def feature_names(model_dir: Path) -> Path:
        return model_dir / "model" / "feature_names.json"

    def relative_to_run(self, path: Path) -> str:
        """A path inside the run, recorded relative to it.

        """
        return str(path.resolve().relative_to(self.run_dir.resolve()))
