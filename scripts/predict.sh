#!/bin/bash
#
# Stage 6 -- inference.
#
# Usage: make predict INSTANCE=/path/to/foo.lp MODEL=results/<RUN_ID>/models/<task>/<solver>
#        make predict INSTANCE=/path/to/foo.lp            # the current run's model
#
# Predicts what a solver will do on one instance, using a model some run trained.
# Read-only: writes nothing under results/<RUN_ID>/, because a run records an
# experiment and a prediction about a new instance is not part of one.
#
# Reads no manifest.
#
# Output: stdout. A one-row CSV as well, if OUTPUT_CSV is set.
#
set -euo pipefail
source "$(dirname "$0")/_common.sh"

INSTANCE="${INSTANCE:-}"
OUTPUT_CSV="${OUTPUT_CSV:-}"
MODEL="${MODEL:-}"
TIMEOUT_SEC="${TIMEOUT_SEC:-120}"

if [ -z "${INSTANCE}" ]; then
    echo "ERROR: no INSTANCE given." >&2
    echo "  Usage: make predict INSTANCE=/path/to/foo.lp [MODEL=<model dir>]" >&2
    exit 1
fi
if [ ! -f "${INSTANCE}" ]; then
    echo "ERROR: no such instance: ${INSTANCE}" >&2
    exit 1
fi

if [ -z "${MODEL}" ]; then
    resolve_run_id
    MODEL="${RUN_RESULTS_DIR}/models/${TASK:-runtime_aft}/${SOLVER:-cplex}"
fi
if [[ "${MODEL}" != /* ]]; then
    MODEL="${PROJECT_ROOT}/${MODEL}"
fi

if [ ! -f "${MODEL}/model/model.json" ]; then
    echo "ERROR: no trained model in ${MODEL}." >&2
    echo "  A model directory is results/<RUN_ID>/models/<task>/<solver>." >&2
    echo "  Run 'make ml' first, or name one with MODEL=<dir>." >&2
    exit 1
fi

echo "=================================================================="
echo " Stage 6: inference"
echo "   instance : ${INSTANCE}"
echo "   model    : ${MODEL}"
echo "=================================================================="
echo

python "${SRC_DIR}/stages/predict.py" \
    --instance  "${INSTANCE}" \
    --model-dir "${MODEL}" \
    --timeout   "${TIMEOUT_SEC}" \
    ${OUTPUT_CSV:+--output "${OUTPUT_CSV}"}
