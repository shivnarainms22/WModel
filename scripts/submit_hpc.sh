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
#   bash scripts/submit_hpc.sh 0-3 SEED=1         # a replication of all four
#   bash scripts/submit_hpc.sh 0 STEPS=500 EVAL_ROLLOUTS=50 MEMBERS=2   # quick probe
#
# Array indices map to DMC tasks:
#   0 cartpole/swingup   1 cartpole/balance   2 walker/walk      3 cheetah/run
#   4 pendulum/swingup   5 reacher/easy       6 ball_in_cup/catch 7 finger/spin
#   8 walker/stand       9 hopper/hop        10 acrobot/swingup  11 fish/swim
#
# SUBMIT AT MOST FOUR ELEMENTS AT A TIME. The quota is four queued JOBS and array
# elements count individually, so `--array=4-11` is eight jobs and risks rejection.
# Run 4-7, wait for them to clear, then 8-11.
#
# Verify the task names exist before spending a queue slot on a typo:
#   python -c "from dm_control import suite; \
#     print([t for t in [('pendulum','swingup'),('reacher','easy'),\
#     ('ball_in_cup','catch'),('finger','spin'),('walker','stand'),\
#     ('hopper','hop'),('acrobot','swingup'),('fish','swim')] \
#     if t not in suite.ALL_TASKS])"
#   # prints [] if every name is valid
#
# The quota is four QUEUED jobs, not four simultaneous cards. Elements run as
# GPUs free up — possibly hours apart — and each is a complete result on its own.
#
# SEED is the replication axis, and it varies the training data as well as every
# member's initialisation. Submit replications as SEPARATE four-element arrays
# (SEED=1, then SEED=2) rather than one eight-element array: array elements each
# count against the four-queued-job quota, so a wider array risks rejection.
# Runs land in seed-keyed directories, so replications coexist instead of one
# refusing to overwrite another.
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

# d1028 has killed six of our jobs with SIGKILL (exit 0:9) across three separate
# arrays -- 8874829, 8853412 and 8906252. It is not the workload: MaxRSS was
# 1.4-1.7G against a 16G request, and in the last array three of its four elements
# died at identical elapsed times while the fourth on the same node completed.
# Jobs on other nodes have never shown this. Excluding it is cheaper than
# rediscovering it; override with EXCLUDE_NODES= to test whether it is fixed.
EXCLUDE_NODES="${EXCLUDE_NODES-d1028}"

echo "submitting array ${ARRAY_SPEC}"
[[ "${EXPORTS}" != "ALL" ]] && echo "overrides: ${EXPORTS#ALL,}"
[[ -n "${EXCLUDE_NODES}" ]] && echo "excluding nodes: ${EXCLUDE_NODES}"

JID=$(sbatch \
    --array="${ARRAY_SPEC}" \
    --job-name="wmfd-gate" \
    --output="${LOG_DIR}/gate_%A_%a.log" \
    --export="${EXPORTS}" \
    ${EXCLUDE_NODES:+--exclude="${EXCLUDE_NODES}"} \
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
echo "  ...and traces.npz, which scripts/rescore.py replays on CPU. Any later"
echo "  change to a metric or threshold is a rescore, not another GPU job."
echo
echo "Verify before trusting the run:"
echo "  ls ${SCRATCH}/WModel/runs/gate_*/member_0/    # a checkpoint must exist"
echo "  grep -E 'free_nats|WARNING' ${LOG_DIR}/gate_${JID}_0.log"
echo "  # the header echoes every override; a pinned KL now warns for itself"
echo "  grep 'disagreement magnitude' ${LOG_DIR}/gate_${JID}_0.log"
echo "  # a magnitude near zero means the members learned the same function,"
echo "  # so ensemble disagreement has nothing to report at any threshold"
echo "  grep step_index ${SCRATCH}/WModel/runs/gate_*/results.txt | head -1"
echo "  # step_index must read 0.5000. Anything else means the evaluation is"
echo "  # confounded again and no other row in the table can be trusted."
