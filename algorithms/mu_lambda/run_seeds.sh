#!/usr/bin/env bash
#
# Run (mu + lambda) over a range of seeds, appending each seed's best molecule
# to one summary CSV as it finishes.
#
#   ./run_seeds.sh                     # seeds 1-20
#   ./run_seeds.sh 1 5                 # seeds 1-5
#   N_GEN=5000 POOL_SIZE=2 ./run_seeds.sh 1 20
#
# Every variable run_mu_lambda.sh understands is passed through, since this
# only exports and calls it. The ones worth setting here:
#
#   POOL_SIZE    inference workers PER SEED. With PARALLEL>1 keep
#                PARALLEL * POOL_SIZE at or below your core count.
#   PARALLEL     seeds to run at once (default 1, i.e. sequential).
#   SUMMARY_FILE where the best-per-seed table is appended.
#
# Results are appended as each seed finishes, so an interrupted sweep keeps
# everything completed so far.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

START_SEED=${1:-${START_SEED:-1}}
END_SEED=${2:-${END_SEED:-20}}

FITNESS=${FITNESS:-gpdrp}
PARALLEL=${PARALLEL:-1}
RESULTS_ROOT=${RESULTS_ROOT:-"${SCRIPT_DIR}/results"}
RUN_PREFIX=${RUN_PREFIX:-"${FITNESS}_seed_"}
SUMMARY_FILE=${SUMMARY_FILE:-"${RESULTS_ROOT}/best_per_seed.csv"}
PYTHON=${PYTHON:-python}

mkdir -p "${RESULTS_ROOT}"

run_one_seed() {
    local seed=$1
    local output_dir="${RESULTS_ROOT}/${RUN_PREFIX}${seed}"
    local started
    started=$(date +%s)

    echo ""
    echo "######################################################################"
    echo "# seed ${seed}   ($(date '+%Y-%m-%d %H:%M:%S'))"
    echo "######################################################################"

    # A seed that fails should not abort the sweep: the remaining seeds are
    # independent, and a partial sweep is far more useful than none.
    if ! OUTPUT_DIR="${output_dir}" bash "${SCRIPT_DIR}/run_mu_lambda.sh" "${seed}"; then
        echo "WARNING: seed ${seed} failed; continuing with the rest." >&2
        return 0
    fi

    echo "seed ${seed} finished in $(( $(date +%s) - started ))s"

    cd "${REPO_ROOT}"
    PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
        "${PYTHON}" -m algorithms.mu_lambda.summarize "${output_dir}" \
        --seed "${seed}" --output "${SUMMARY_FILE}" --append || \
        echo "WARNING: could not summarize seed ${seed}" >&2
}

echo "======================================================================"
echo "(mu + lambda) sweep, seeds ${START_SEED}-${END_SEED}"
echo "  fitness   ${FITNESS}"
echo "  parallel  ${PARALLEL} seed(s) at a time"
echo "  results   ${RESULTS_ROOT}/${RUN_PREFIX}<seed>"
echo "  summary   ${SUMMARY_FILE}"
echo "======================================================================"

if [ "${PARALLEL}" -le 1 ]; then
    for seed in $(seq "${START_SEED}" "${END_SEED}"); do
        run_one_seed "${seed}"
    done
else
    # Bounded concurrency: hold at most PARALLEL background jobs at once.
    for seed in $(seq "${START_SEED}" "${END_SEED}"); do
        while [ "$(jobs -rp | wc -l)" -ge "${PARALLEL}" ]; do
            wait -n
        done
        run_one_seed "${seed}" &
    done
    wait
fi

echo ""
echo "======================================================================"
echo "Sweep complete: seeds ${START_SEED}-${END_SEED}"
echo "  summary   ${SUMMARY_FILE}"
echo "  figures   python -m algorithms.mu_lambda.performance \\"
echo "              --seeds ${RESULTS_ROOT}/${RUN_PREFIX}* -o ${RESULTS_ROOT}/figures"
echo "======================================================================"
