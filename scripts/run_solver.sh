#!/bin/bash
#
# Stage 3 -- solver runs. This produces the label.
#
# Usage: make runtimes EXPERIMENT=experiments/toy.toml [SOLVER=cplex]
#
# Runs every solver the config declares, or just SOLVER if one is named.
#
# The measured quantity is wall-clock runtime, so max_parallel is kept below the core
# count: concurrent solves that contend inflate each other's runtimes.
#
#
# Output: results/<RUN_ID>/runs/<solver>/runs.csv
#         results/<RUN_ID>/runs/<solver>/logs/<instance>.log
#
set -euo pipefail
source "$(dirname "$0")/_common.sh"

resolve_experiment
resolve_run_id

NUM_SHARDS="$(run_setting num_shards 8)"
MAX_PARALLEL="$(run_setting max_parallel 4)"

INSTANCES_CSV="${RUN_RESULTS_DIR}/dataset/instances.csv"
if [ ! -f "${INSTANCES_CSV}" ]; then
    echo "ERROR: ${INSTANCES_CSV} missing. Run 'make dataset' first." >&2
    exit 1
fi

INSTANCE_COUNT=$(( $(wc -l < "${INSTANCES_CSV}") - 1 ))
CORE_COUNT=$(python3 -c 'import os; print(os.cpu_count() or 1)')

if [ "${MAX_PARALLEL}" -gt "${CORE_COUNT}" ]; then
    echo "WARNING: ${MAX_PARALLEL} concurrent solves exceeds ${CORE_COUNT} cores."
    echo "         They will contend, and the measured runtimes -- the label this"
    echo "         experiment predicts -- will be inflated."
fi

for solver in $(solvers_to_run); do
    echo "=================================================================="
    echo " Stage 3: solver runs (${solver})"
    echo "   RUN_ID      : ${RUN_ID}"
    echo "   experiment  : ${EXPERIMENT}"
    echo "   instances   : ${INSTANCE_COUNT}"
    echo "   concurrency : ${MAX_PARALLEL} solves on ${CORE_COUNT} cores"
    echo "=================================================================="

    seq 0 $((NUM_SHARDS - 1)) | xargs -I {} -P "${MAX_PARALLEL}" \
        python "${SRC_DIR}/stages/run_solver.py" \
            --config     "${EXPERIMENT}" \
            --run-dir    "${RUN_RESULTS_DIR}" \
            --solver     "${solver}" \
            --shard-id   {} \
            --num-shards "${NUM_SHARDS}"

    python "${SRC_DIR}/stages/finalize.py" \
        --config  "${EXPERIMENT}" \
        --run-dir "${RUN_RESULTS_DIR}" \
        --stage   solver \
        --solver  "${solver}"
    echo
done

echo "Stage 3 complete."
