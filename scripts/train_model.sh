#!/bin/bash
#
# Stage 4 -- the model.
#
# Usage: make ml EXPERIMENT=experiments/toy.toml [SOLVER=cplex] [TASK=runtime_aft]
#
# One model per (task, solver). Joins that solver's runs to the explanatory
# variables, derives the task's targets, tunes on a training split and reports on a
# held-out one.
#
# Output: results/<RUN_ID>/models/<task>/<solver>/
#
set -euo pipefail
source "$(dirname "$0")/_common.sh"

resolve_experiment
resolve_run_id

for task in $(tasks_to_run); do
    for solver in $(solvers_to_run); do
        RUNS_CSV="${RUN_RESULTS_DIR}/runs/${solver}/runs.csv"
        if [ ! -f "${RUNS_CSV}" ]; then
            echo "ERROR: ${RUNS_CSV} missing." >&2
            echo "  Run 'make runtimes SOLVER=${solver}' first." >&2
            exit 1
        fi

        echo "=================================================================="
        echo " Stage 4: model (${task} / ${solver})"
        echo "   RUN_ID     : ${RUN_ID}"
        echo "   experiment : ${EXPERIMENT}"
        echo "   output     : ${RUN_RESULTS_DIR}/models/${task}/${solver}"
        echo "=================================================================="

        echo
        echo "--- 4a: model matrix ---"
        python "${SRC_DIR}/stages/build_model_matrix.py" \
            --config  "${EXPERIMENT}" \
            --run-dir "${RUN_RESULTS_DIR}" \
            --solver  "${solver}" \
            --task    "${task}"

        echo
        echo "--- 4b: tune on the training split, report on the held-out one ---"
        python "${SRC_DIR}/stages/train.py" \
            --config  "${EXPERIMENT}" \
            --run-dir "${RUN_RESULTS_DIR}" \
            --solver  "${solver}" \
            --task    "${task}"
        echo
    done
done

echo "Stage 4 complete."
