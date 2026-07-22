#!/usr/bin/env bash
# Submit the WModel validation gate to Northeastern Explorer (SLURM).
#
# Usage:
#   bash scripts/submit_hpc.sh [array_spec] [key=value ...]
#
# Examples:
#   bash scripts/submit_hpc.sh 0                  # cartpole/swingup only (START HERE)
#   bash scripts/submit_hpc.sh 0-3                # all four tasks
#   bash scripts/submit_hpc.sh 0 FREE_NATS=0.1    # override the KL floor
#   bash scripts/submit_hpc.sh 0 STEPS=500 EVAL_ROLLOUTS=50 MEMBERS=2   # quick probe
#
# Array indices map to DMC tasks:
#   0 cartpole/swingup   1 cartpole/balance   2 walker/walk   3 cheetah/run
#
# The quota is four QUEUED jobs, not four simultaneous cards. Elements run as
# GPUs free up — possibly hours apart — and each is a complete result on its own.
#
# ALWAYS cd into this repo before running. A sibling project (TinyLM, DiffMamba)
# with the same script names means submitting from the wrong directory runs the
# WRONG project's code — that happened, and it crash-looped writing nothing.

set -euo pipefail

ARRAY_SPEC="${1:-0}"
shift || true

SCRATCH="/scratch/${USER}"
REPO="${HOME}/WModel"
LOG_DIR="${SCRATCH}/WModel/logs"
mkdir -p "${LOG_DIR}"

if [[ ! -f "${REPO}/scripts/hpc_job.sh" ]]; then
    echo "ERROR: ${REPO}/scripts/hpc_job.sh not found. Is the repo synced?" >&2
    exit 1
fi

# Collect key=value overrides into the export list.
EXPORTS="ALL"
for kv in "$@"; do
    case "${kv}" in
        *=*) EXPORTS="${EXPORTS},${kv}" ;;
        *)   echo "ERROR: expected key=value, got '${kv}'" >&2; exit 1 ;;
    esac
done

echo "submitting array ${ARRAY_SPEC}"
[[ "${EXPORTS}" != "ALL" ]] && echo "overrides: ${EXPORTS#ALL,}"

JID=$(sbatch \
    --array="${ARRAY_SPEC}" \
    --job-name="wmfd-gate" \
    --output="${LOG_DIR}/gate_%A_%a.log" \
    --export="${EXPORTS}" \
    "${REPO}/scripts/hpc_job.sh" \
    | awk '{print $NF}')

echo "Submitted as job ${JID}."
echo
echo "Monitor:"
echo "  squeue -u ${USER}"
echo "  tail -f ${LOG_DIR}/gate_${JID}_0.log"
echo
echo "Results land in:"
echo "  ${SCRATCH}/WModel/runs/gate_<domain>_<task>/results.{txt,json}"
echo
echo "Verify before trusting the run:"
echo "  ls ${SCRATCH}/WModel/runs/gate_*/member_0/    # a checkpoint must exist"
echo "  grep -E 'loss|kl' ${LOG_DIR}/gate_${JID}_0.log"
echo "  # kl pinned at exactly 1.0000 => free_nats too high, prior is NOT training"
