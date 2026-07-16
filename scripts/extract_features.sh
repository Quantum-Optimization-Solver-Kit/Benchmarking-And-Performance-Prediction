#!/bin/bash
#
# Stage 2 -- explanatory variables.
#
# Usage: make features EXPERIMENT=experiments/toy.toml
#
# Runs the configured feature extractor over every instance in the run's dataset.
# Work is partitioned by a hash of the instance name; shards do not coordinate, so a
# crashed shard can be re-run on its own.
#
# Names no extractor and no extractor parameter: both are the config's.
#
# Output: results/<RUN_ID>/features/<extractor>/features.csv
#         results/<RUN_ID>/features/<extractor>/failures.csv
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

echo "=================================================================="
echo " Stage 2: explanatory variables"
echo "   RUN_ID     : ${RUN_ID}"
echo "   experiment : ${EXPERIMENT}"
echo "   instances  : $(( $(wc -l < "${INSTANCES_CSV}") - 1 ))"
echo "   shards     : ${NUM_SHARDS} (${MAX_PARALLEL} at a time)"
echo "=================================================================="

seq 0 $((NUM_SHARDS - 1)) | xargs -I {} -P "${MAX_PARALLEL}" \
    python "${SRC_DIR}/stages/extract_features.py" \
        --config     "${EXPERIMENT}" \
        --run-dir    "${RUN_RESULTS_DIR}" \
        --shard-id   {} \
        --num-shards "${NUM_SHARDS}"

# Merge the parts, summarize, record the manifest. One process, after the fan-out.
python "${SRC_DIR}/stages/finalize.py" \
    --config  "${EXPERIMENT}" \
    --run-dir "${RUN_RESULTS_DIR}" \
    --stage   features

echo
echo "Stage 2 complete."
