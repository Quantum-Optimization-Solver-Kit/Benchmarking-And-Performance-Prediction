#!/bin/bash
#
# Stage 1 -- dataset.
#
# Usage: make dataset EXPERIMENT=experiments/toy.toml
#
# Mints the RUN_ID for the whole experiment and records which instances this run is
# about. Later stages read their work list from the table it produces and inherit the
# RUN_ID via results/.current_run.
#
# Output: results/<RUN_ID>/dataset/instances.csv
#         results/<RUN_ID>/config.toml   (the resolved config)
#
set -euo pipefail
source "$(dirname "$0")/_common.sh"

resolve_experiment

# An explicit RUN_ID wins, so a caller can pin several stages to one run. Otherwise
# this stage, and only this stage, mints one.
RUN_ID="${RUN_ID:-$(mint_run_id)}"
export RUN_ID
RUN_RESULTS_DIR="${RESULTS_DIR}/${RUN_ID}"

mkdir -p "${RUN_RESULTS_DIR}"

echo "=================================================================="
echo " Stage 1: dataset"
echo "   RUN_ID     : ${RUN_ID}"
echo "   experiment : ${EXPERIMENT}"
echo "   output     : ${RUN_RESULTS_DIR}/dataset/instances.csv"
echo "=================================================================="

python "${SRC_DIR}/stages/build_dataset.py" \
    --config  "${EXPERIMENT}" \
    --run-dir "${RUN_RESULTS_DIR}"

# Downstream stages pick this up unless the caller overrides RUN_ID explicitly.
echo "${RUN_ID}" > "${RESULTS_DIR}/.current_run"

echo
echo "Stage 1 complete. RUN_ID=${RUN_ID}"
