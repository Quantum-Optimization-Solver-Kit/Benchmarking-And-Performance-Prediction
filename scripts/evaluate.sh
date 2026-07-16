#!/bin/bash
#
# Stage 5 -- evaluation.
#
# Usage: make evaluate EXPERIMENT=experiments/toy.toml [SOLVER=cplex] [TASK=runtime_aft]
#
# Scores the held-out predictions and draws the figures. Separate from training so
# the figures can be redrawn without refitting.
#
# Output: results/<RUN_ID>/models/<task>/<solver>/figs/
#
set -euo pipefail
source "$(dirname "$0")/_common.sh"

resolve_experiment
resolve_run_id

for task in $(tasks_to_run); do
    for solver in $(solvers_to_run); do
        MODEL_DIR="${RUN_RESULTS_DIR}/models/${task}/${solver}"
        if [ ! -f "${MODEL_DIR}/predictions/predictions.csv" ]; then
            echo "ERROR: no predictions in ${MODEL_DIR}." >&2
            echo "  Run 'make ml' first." >&2
            exit 1
        fi

        echo "=================================================================="
        echo " Stage 5: evaluation (${task} / ${solver})"
        echo "   RUN_ID : ${RUN_ID}"
        echo "   model  : ${MODEL_DIR}"
        echo "=================================================================="
        echo

        python "${SRC_DIR}/stages/evaluate.py" \
            --config  "${EXPERIMENT}" \
            --run-dir "${RUN_RESULTS_DIR}" \
            --solver  "${solver}" \
            --task    "${task}"
        echo
    done
done

echo "Stage 5 complete."
