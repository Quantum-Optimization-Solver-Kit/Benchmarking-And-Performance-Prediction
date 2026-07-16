"""Record what a run did, so its numbers can be read later.

Each stage merges its parameters into ``results/<RUN_ID>/manifest.json``, so the
finished file covers the whole pipeline.

The host is recorded because the label is wall-clock runtime and some features
are timings.

Tool versions are recorded per plugin, from each plugin's ``describe_version()``,
under ``stages.<stage>.plugin.version``.

Stages call ``update_manifest`` with values from the typed config, so a budget is
stored as a number.
"""

from __future__ import annotations

import json
import os
import platform
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def describe_host() -> dict[str, Any]:
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }


def update_manifest(
    manifest_path: Path, stage_name: str, parameters: dict[str, Any]
) -> None:
    """Merge one stage's parameters into the run manifest."""
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
    else:
        manifest = {
            "run_id": manifest_path.parent.name,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "host": describe_host(),
            "stages": {},
        }

    manifest.setdefault("stages", {})[stage_name] = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **parameters,
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def read_parameter(manifest_path: Path, dotted_key: str) -> Any:
    """Look one value up by path, e.g. 'stages.solvers_cplex.time_budget_sec'.

    A later stage sometimes needs a parameter an earlier one chose.
    """
    value: Any = json.loads(manifest_path.read_text())
    for part in dotted_key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise KeyError(f"{manifest_path} has no '{dotted_key}'")
        value = value[part]
    return value


def require_agreement(
    manifest_path: Path, dotted_key: str, value: Any, parameter_name: str
) -> Any:
    """Check a config parameter against the manifest, and raise if they differ.

    The manifest has precedence: it holds what was enforced when the data was collected.
    """
    recorded = read_parameter(manifest_path, dotted_key)
    if recorded != value:
        raise ValueError(
            f"{parameter_name} disagrees with the run that produced these results: "
            f"the config says {value!r}, but {manifest_path} recorded {recorded!r} "
            f"at '{dotted_key}'.\n"
            f"The manifest is what was actually enforced. Either point this stage at "
            f"the config the run was made with, or make a new run."
        )
    return recorded
