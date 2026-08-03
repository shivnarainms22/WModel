#!/usr/bin/env bash
# Submit the WModel ViZDoom pixel arm to Northeastern Explorer (SLURM).
#
# Usage:
#   bash scripts/submit_pixel.sh [array_spec] [key=value ...]
#
# Examples:
#   bash scripts/submit_pixel.sh 0 STEPS=500 TRAIN_TRAJECTORIES=200 EVAL_ROLLOUTS=50
#       ^ THE TIMED PROBE. Run this first, alone. See below.
#   bash scripts/submit_pixel.sh 0-2 SEED=0     # all three scenarios, seed 0
#   bash scripts/submit_pixel.sh 0-2 SEED=1     # the replication, submitted separately
#
# Array indices map to scenarios:
#   0 basic   1 defend_the_center   2 my_way_home
#
# Predicted before any training, and the point of the arm: spread ratio should
# fall basic > defend_the_center > my_way_home, and detector performance should
# follow it. `my_way_home` is predicted to defeat reconstruction_error and
# conformal_latent outright.
#
# THE PROBE IS NOT OPTIONAL. The DMC arm's 14 min/model was almost entirely fixed
# per-step overhead, not compute, so it cannot be extrapolated to a conv stack.
# Run one capped probe, measure the per-step time, and cost the remaining five
# runs from that measurement BEFORE submitting them.
#
# The quota is four QUEUED jobs, not four simultaneous cards. Submit SEED=0 and
# SEED=1 as separate three-element arrays; elements count individually.
#
# ALWAYS cd into this repo before running. A sibling project with the same script
# names means submitting from the wrong directory runs the WRONG project's code.

set -euo pipefail

ARRAY_SPEC="${1:-0}"
shift || true

SCRATCH="/scratch/${USER}"
REPO="${HOME}/WModel"
LOG_DIR="${SCRATCH}/WModel/logs"
mkdir -p "${LOG_DIR}"

if [[ ! -f "${REPO}/scripts/hpc_pixel_job.sh" ]]; then
    echo "ERROR: ${REPO}/scripts/hpc_pixel_job.sh not found. Is the repo synced?" >&2
    exit 1
fi

EXPORTS="ALL"
for kv in "$@"; do
    case "${kv}" in
        *=*) EXPORTS="${EXPORTS},${kv}" ;;
        *)   echo "ERROR: expected key=value, got '${kv}'" >&2; exit 1 ;;
    esac
done

# See scripts/submit_hpc.sh: d1028 has SIGKILLed six jobs across three arrays with
# MaxRSS at a tenth of the request. The same exclusion applies here.
EXCLUDE_NODES="${EXCLUDE_NODES-d1028}"

echo "submitting array ${ARRAY_SPEC}"
[[ "${EXPORTS}" != "ALL" ]] && echo "overrides: ${EXPORTS#ALL,}"
[[ -n "${EXCLUDE_NODES}" ]] && echo "excluding nodes: ${EXCLUDE_NODES}"

JID=$(sbatch \
    --array="${ARRAY_SPEC}" \
    --job-name="wmfd-pixel" \
    --output="${LOG_DIR}/pixel_%A_%a.log" \
    --export="${EXPORTS}" \
    ${EXCLUDE_NODES:+--exclude="${EXCLUDE_NODES}"} \
    "${REPO}/scripts/hpc_pixel_job.sh" \
    | awk '{print $NF}')

echo "Submitted as job ${JID}."
echo
echo "Monitor:"
echo "  squeue -u ${USER}"
echo "  tail -f ${LOG_DIR}/pixel_${JID}_0.log"
echo
echo "Results land in:"
echo "  ${SCRATCH}/WModel/runs/pixel_<scenario>_s<seed>/results.{txt,json}"
echo "  ...and traces.npz, which scripts/rescore.py replays on CPU."
echo
echo "Verify before trusting the run:"
echo "  grep 'held-out reconstruction' ${LOG_DIR}/pixel_${JID}_0.log"
echo "  # the model MUST beat the mean-frame baseline. rc=1 means it did not,"
echo "  # and every detector row in that log is measuring an untrained model."
echo "  grep 'spread ratio' ${LOG_DIR}/pixel_${JID}_0.log"
echo "  # the arm's outcome measure. Predicted ordering:"
echo "  #   basic > defend_the_center > my_way_home"
echo "  grep step_index ${SCRATCH}/WModel/runs/pixel_*/results.txt | head -1"
echo "  # step_index must read 0.5000. Anything else means the evaluation is"
echo "  # confounded and no other row in the table can be trusted."
echo "  sacct -j ${JID} -o JobID%18,State,MaxRSS,Elapsed"
echo "  # MaxRSS justifies --mem=32G, and Elapsed is what costs the rest of the arm."
