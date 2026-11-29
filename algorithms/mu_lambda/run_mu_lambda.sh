#!/usr/bin/env bash
#
# Run one (mu + lambda) search.
#
#   ./run_mu_lambda.sh                 # defaults, seed 42
#   ./run_mu_lambda.sh 7               # seed 7
#   SEED=7 N_GEN=5000 ./run_mu_lambda.sh
#   ./run_mu_lambda.sh 7 --crossover-rate 0.3 --verbose
#
# Every knob below is an environment variable with a default, so you can either
# edit this file or override per run without touching it. The first positional
# argument, if it is a number, is the seed; anything else is passed straight
# through to main.py, so a flag this script does not know about still works.
#
# Run `python main.py --fitness-function gpdrp --help` for the full flag list,
# including whichever fitness function you select.

set -euo pipefail

# Locate the repository from this script, not from a hardcoded home directory,
# so a clone anywhere works.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# ─── seed and pass-through arguments ────────────────────────────────────────
SEED=${SEED:-42}
if [[ ${1:-} =~ ^[0-9]+$ ]]; then
    SEED=$1
    shift
fi
EXTRA_ARGS=("$@")

# ─── which fitness function ─────────────────────────────────────────────────
# Anything registered in DRP_Fitness_Functions. Only 'gpdrp' exists today; the
# selected function contributes its own flags, so the GPDRP block below applies
# when FITNESS=gpdrp.
FITNESS=${FITNESS:-gpdrp}

# ─── (mu + lambda) parameters ───────────────────────────────────────────────
MU=${MU:-10}                       # parents kept each generation
LAMBDA=${LAMBDA:-20}               # offspring per generation
N_GEN=${N_GEN:-2000}               # LAMBDA * N_GEN is the evaluation budget
                                   #   20 x 2000  =  40,000
                                   #   20 x 5000  = 100,000
TOURNAMENT_SIZE=${TOURNAMENT_SIZE:-3}
CROSSOVER_RATE=${CROSSOVER_RATE:-0.0}   # 0 = mutation only

# ─── variation and search space ─────────────────────────────────────────────
ATOM_SET=${ATOM_SET:-gpdrp}        # allowed elements + size/weight window
ENCODING=${ENCODING:-smiles}       # representation mutation operates on

# Seed molecules. Bundled sets live in
# DRP_Fitness_Functions/gpdrp/starting_sets/ -- initial_molecules.txt,
# initial_molecules_gdsc2.txt, initial_molecules_iv.txt. Give an absolute path
# for anything else. Fewer than MU molecules and the rest are synthesised.
INITIAL_POPULATION_FILE=${INITIAL_POPULATION_FILE:-\
"${REPO_ROOT}/DRP_Fitness_Functions/gpdrp/starting_sets/initial_molecules.txt"}

# ─── GPDRP: what to predict against ─────────────────────────────────────────
# single  : score against ONE cell line (CELL_LINE below)
# average : score against a panel of cell lines and average
INFERENCE_MODE=${INFERENCE_MODE:-single}
CELL_LINE=${CELL_LINE:-22RV1}      # used when INFERENCE_MODE=single

# Used when INFERENCE_MODE=average. Empty means the full panel (~550 lines).
# Bundled lists: starting_sets/gdsc2_cell_lines.txt (460 lines)
#                starting_sets/ovarian_cell_lines.txt (18 lines)
CELL_LINES_FILE=${CELL_LINES_FILE:-}

# ─── GPDRP: where the model lives ───────────────────────────────────────────
# Empty values let config.py resolve these ($GPDRP_DIR, $GPDRP_PYTHON, and the
# usual conda roots). Set them only to override.
GPDRP_DIR=${GPDRP_DIR:-}
GPDRP_PYTHON=${GPDRP_PYTHON:-}
POOL_SIZE=${POOL_SIZE:-}           # inference workers; lower it when running
                                   # several seeds at once

# ─── GPDRP: drug-likeness gates ─────────────────────────────────────────────
QED_MIN=${QED_MIN:-0.3}            # reject below this QED
SA_MAX=${SA_MAX:-6.0}              # reject above this synthetic-accessibility

# ─── GPDRP: pre-inference structural screen ─────────────────────────────────
# chemistry : hand-authored feasibility rules
# motif     : motifs derived mechanically as absent from GDSC2
FILTER_MODE=${FILTER_MODE:-chemistry}
MOTIF_SET=${MOTIF_SET:-rare2}      # which derived set, when FILTER_MODE=motif
DISABLE_FILTER=${DISABLE_FILTER:-} # space-separated rule names to skip, e.g.
                                   # "azo_group nitrogen_catenation"
NO_STRUCTURAL_FILTER=${NO_STRUCTURAL_FILTER:-0}   # 1 turns the screen OFF
                                   # (ablation only: this is the setting that
                                   # converged on boron oligomers)

# ─── output ─────────────────────────────────────────────────────────────────
OUTPUT_DIR=${OUTPUT_DIR:-"${SCRIPT_DIR}/results/${FITNESS}_seed_${SEED}"}
SAVE_FREQUENCY=${SAVE_FREQUENCY:-10}   # population snapshot every N generations
LOG_FREQUENCY=${LOG_FREQUENCY:-1}
VERBOSE=${VERBOSE:-1}              # 1 logs each molecule's accept/reject reason
FORCE_OVERWRITE=${FORCE_OVERWRITE:-0}

PYTHON=${PYTHON:-python}

# ─── refuse to clobber a finished run ───────────────────────────────────────
# A full run is hours of compute. Overwriting one silently has happened before.
if [ -d "${OUTPUT_DIR}" ] && [ -n "$(ls -A "${OUTPUT_DIR}" 2>/dev/null)" ]; then
    if [ "${FORCE_OVERWRITE}" != "1" ]; then
        echo "ERROR: ${OUTPUT_DIR} already exists and is not empty." >&2
        echo "       Set OUTPUT_DIR=<new path> to write elsewhere," >&2
        echo "       or FORCE_OVERWRITE=1 to overwrite it deliberately." >&2
        exit 1
    fi
    echo "WARNING: overwriting ${OUTPUT_DIR} (FORCE_OVERWRITE=1)" >&2
fi

# ─── assemble the command ───────────────────────────────────────────────────
ARGS=(
    --fitness-function "${FITNESS}"
    --mu "${MU}"
    --lambda "${LAMBDA}"
    --n-gen "${N_GEN}"
    --tournament-size "${TOURNAMENT_SIZE}"
    --crossover-rate "${CROSSOVER_RATE}"
    --atom-set "${ATOM_SET}"
    --encoding "${ENCODING}"
    --initial-population-file "${INITIAL_POPULATION_FILE}"
    --output-dir "${OUTPUT_DIR}"
    --save-frequency "${SAVE_FREQUENCY}"
    --log-frequency "${LOG_FREQUENCY}"
    --seed "${SEED}"
)

if [ "${FITNESS}" = "gpdrp" ]; then
    ARGS+=(
        --cell-line "${CELL_LINE}"
        --inference-mode "${INFERENCE_MODE}"
        --qed-min "${QED_MIN}"
        --sa-max "${SA_MAX}"
        --filter-mode "${FILTER_MODE}"
        --motif-set "${MOTIF_SET}"
    )
    [ -n "${CELL_LINES_FILE}" ] && ARGS+=(--cell-lines-file "${CELL_LINES_FILE}")
    [ -n "${GPDRP_DIR}" ]       && ARGS+=(--gpdrp-dir "${GPDRP_DIR}")
    [ -n "${GPDRP_PYTHON}" ]    && ARGS+=(--gpdrp-python "${GPDRP_PYTHON}")
    [ -n "${POOL_SIZE}" ]       && ARGS+=(--pool-size "${POOL_SIZE}")
    # Unquoted on purpose: a space-separated list becomes separate arguments.
    # shellcheck disable=SC2206
    [ -n "${DISABLE_FILTER}" ]  && ARGS+=(--disable-filter ${DISABLE_FILTER})
    [ "${NO_STRUCTURAL_FILTER}" = "1" ] && ARGS+=(--no-structural-filter)
fi

[ "${VERBOSE}" = "1" ] && ARGS+=(--verbose)

# ─── run ────────────────────────────────────────────────────────────────────
echo "======================================================================"
echo "(mu + lambda)  seed ${SEED}"
echo "  fitness   ${FITNESS}"
if [ "${FITNESS}" = "gpdrp" ]; then
    if [ "${INFERENCE_MODE}" = "average" ]; then
        echo "  target    average over ${CELL_LINES_FILE:-the full cell-line panel}"
    else
        echo "  target    cell line ${CELL_LINE}"
    fi
    echo "  screen    ${FILTER_MODE}$([ "${FILTER_MODE}" = "motif" ] && echo " (${MOTIF_SET})")  qed>=${QED_MIN}  sa<=${SA_MAX}"
fi
echo "  strategy  mu=${MU} lambda=${LAMBDA} n_gen=${N_GEN}  budget=$((LAMBDA * N_GEN))"
echo "  seeds     ${INITIAL_POPULATION_FILE}"
echo "  output    ${OUTPUT_DIR}"
echo "======================================================================"

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

"${PYTHON}" algorithms/mu_lambda/main.py "${ARGS[@]}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"

echo ""
echo "======================================================================"
echo "Done. Results in ${OUTPUT_DIR}"
echo "  figures:  python -m algorithms.mu_lambda.performance '${OUTPUT_DIR}'"
echo "  best:     python -m algorithms.mu_lambda.summarize   '${OUTPUT_DIR}'"
echo "======================================================================"
