#!/bin/bash
#
# Shared shell setup, sourced by every stage script. Not executable on its own.
#
# The shell tier resolves the RUN_ID, creates the run directory, fans the shards out
# and hands the config to Python. It owns no experiment parameter: those live in
# experiments/*.toml and the stages read them from there.

# /app inside the container; overridable so a stage can be exercised on the host.
export PROJECT_ROOT="${PROJECT_ROOT:-/app}"
export DATA_DIR="${PROJECT_ROOT}/data"
export RESULTS_DIR="${PROJECT_ROOT}/results"
export TOOLS_DIR="${PROJECT_ROOT}/tools"
export SRC_DIR="${PROJECT_ROOT}/src"
export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"

# Which experiment.
EXPERIMENT="${EXPERIMENT:-experiments/mip-cplex-runtime.toml}"

# Resolve the config to an absolute path.
resolve_experiment() {
    if [[ "${EXPERIMENT}" != /* ]]; then
        EXPERIMENT="${PROJECT_ROOT}/${EXPERIMENT}"
    fi
    if [ ! -f "${EXPERIMENT}" ]; then
        echo "ERROR: no such experiment config: ${EXPERIMENT}" >&2
        echo "  Available:" >&2
        ls -1 "${PROJECT_ROOT}"/experiments/*.toml 2>/dev/null | sed 's|^|    |' >&2
        exit 1
    fi
    export EXPERIMENT
}

# Querying config
_query_config() {
    python3 -c "
import sys
from pathlib import Path
sys.path.insert(0, '${SRC_DIR}')
from core.config import load_toml
document = load_toml(Path('${EXPERIMENT}'))
$1
"
}

run_setting() {
    _query_config "print(document.get('run', {}).get('$1', $2))"
}

# The solvers or tasks this run covers: the named one, or all the config declares.
_declared() {
    _query_config "print(' '.join(entry['plugin'] for entry in document.get('$1', [])))"
}

solvers_to_run() {
    if [ -n "${SOLVER:-}" ]; then echo "${SOLVER}"; else _declared solvers; fi
}

tasks_to_run() {
    if [ -n "${TASK:-}" ]; then echo "${TASK}"; else _declared tasks; fi
}

# Mint a new RUN_ID. Only stage 1 does this.
mint_run_id() {
    python3 -c 'import secrets, datetime; print(datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3))'
}

# Resolve the RUN_ID for a follow-up stage: an explicit RUN_ID wins, otherwise the
# run stage 1 last completed.
resolve_run_id() {
    if [ -z "${RUN_ID:-}" ] && [ -f "${RESULTS_DIR}/.current_run" ]; then
        RUN_ID="$(cat "${RESULTS_DIR}/.current_run")"
    fi

    if [ -z "${RUN_ID:-}" ]; then
        echo "ERROR: No RUN_ID set and ${RESULTS_DIR}/.current_run is missing." >&2
        echo "  Run 'make dataset' first, or pass RUN_ID=<id> explicitly." >&2
        exit 1
    fi

    if [ ! -d "${RESULTS_DIR}/${RUN_ID}" ]; then
        echo "ERROR: results/${RUN_ID} does not exist." >&2
        exit 1
    fi

    export RUN_ID
    export RUN_RESULTS_DIR="${RESULTS_DIR}/${RUN_ID}"
}
