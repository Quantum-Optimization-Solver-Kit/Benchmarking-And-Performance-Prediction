"""Stage 6: predict, for one instance a model has never seen.

Describes the instance as stage 2 would and asks a stage 4b model what it expects.

Takes a model directory, not a run and not a config, and reads everything from its
`model.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from pathlib import Path

from core.features import ExtractionFailure
from core.layout import RunLayout
from core.registry import EXTRACTORS, TASKS
from features.encoding import align_to_model


def load_model_manifest(model_dir: Path) -> dict:
    path = RunLayout.model_manifest(model_dir)
    if not path.is_file():
        raise SystemExit(
            f"ERROR: {model_dir} is not a trained model -- no {path.name}.\n"
            f"  A model directory is results/<RUN_ID>/models/<task>/<solver>."
        )
    return json.loads(path.read_text())


def warn_on_host_mismatch(recorded: dict) -> None:
    """Say so when the model was trained somewhere else, but do not refuse.

    The probing and timing features are measured wherever they are computed, so a
    model trained elsewhere is being fed shifted columns, and what it predicts is a
    runtime on that machine.
    """
    trained_on = recorded.get("host", {}).get("machine")
    current = platform.machine()
    if trained_on and trained_on != current:
        print(
            f"WARNING: this model was trained on {trained_on}, but you are on {current}.\n"
            f"         The probing and timing features are machine-dependent, and the\n"
            f"         prediction is a runtime on {trained_on}. Treat it as indicative.\n",
            file=sys.stderr,
        )


def write_prediction_csv(output_path: Path, row: dict[str, object]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", required=True, type=Path,
                        help="The instance to predict on.")
    parser.add_argument("--model-dir", required=True, type=Path,
                        help="A trained model: results/<RUN_ID>/models/<task>/<solver>.")
    parser.add_argument("--timeout", required=True, type=float,
                        help="Seconds before the extraction is abandoned. This stage's "
                             "own choice: nothing downstream depends on it.")
    parser.add_argument("--output", type=Path,
                        help="Optional: write the prediction as a one-row CSV here.")
    arguments = parser.parse_args()

    if not arguments.instance.is_file():
        sys.exit(f"ERROR: no such instance: {arguments.instance}")

    import plugins

    recorded = load_model_manifest(arguments.model_dir)
    warn_on_host_mismatch(recorded)

    # Rebuilt exactly as the training run configured it.
    extractor_record = recorded["feature_extractor"]
    extractor = EXTRACTORS.create(
        extractor_record["plugin"],
        {**extractor_record["params"], "timeout_sec": arguments.timeout},
    )
    extractor.precheck()

    task = TASKS.create(recorded["task"], {})
    params = recorded["task_params"]

    print(f"instance   : {arguments.instance.name}")
    print(f"model      : {arguments.model_dir}")
    print(f"task       : {recorded['task']} / {recorded['solver']}")
    print(
        f"extractor  : {extractor_record['plugin']} "
        f"{extractor_record['params']} (inherited from the training run)"
    )

    raw_row = extractor.extract(arguments.instance)
    if isinstance(raw_row, ExtractionFailure):
        sys.exit(
            f"ERROR: could not describe {raw_row.instance} "
            f"[{raw_row.reason.value}]: {raw_row.detail}"
        )

    aligned = align_to_model(raw_row, extractor.spec(), recorded["feature_names"])
    for concern in aligned.concerns:
        print(f"WARNING: {concern}", file=sys.stderr)

    model = task.load_model(RunLayout.model_artifacts_dir(arguments.model_dir))
    prediction = model.predict(aligned.frame)

    row = task.prediction_row(prediction, params)

    print()
    for line in task.render_prediction(row):
        print(line)

    if arguments.output:
        write_prediction_csv(
            arguments.output,
            {
                "instance": arguments.instance.name,
                "model_dir": str(arguments.model_dir),
                "task": recorded["task"],
                "solver": recorded["solver"],
                **row,
            },
        )
        print(f"written    : {arguments.output}")


if __name__ == "__main__":
    main()
