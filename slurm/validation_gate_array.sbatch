#!/bin/bash
#SBATCH --job-name=wmfd-gate
#SBATCH --partition=gpu
#SBATCH --array=0-3
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=07:50:00
#SBATCH --requeue
#SBATCH --signal=B:SIGTERM@180
#SBATCH --output=/scratch/%u/wmodel/logs/%x-%A_%a.out
#SBATCH --error=/scratch/%u/wmodel/logs/%x-%A_%a.err

# Validation gate across four DMC tasks, one per array element.
#
# WHY AN ARRAY AND NOT A 4-GPU JOB:
# The quota is four *queued jobs*, not four simultaneous cards — they run as
# GPUs free up, possibly hours apart. So:
#   * each element requests ONE gpu. `--gres=gpu:a100:4` would block until four
#     cards were free on a single node, a far rarer scheduling event.
#   * elements are fully independent. Nothing waits on a sibling, and if only
#     one ever runs it still produces a complete, usable result for its task.
#   * everything is checkpoint-resumable, because elements start late and get
#     preempted.
#
# Every other choice below traces to a TinyLM / DiffMamba / Parameter Golf
# post-mortem — see CLAUDE.md before changing any of them.

set -euo pipefail

# One DMC task per array index. Independent results, not shards of one result.
DOMAINS=(cartpole cartpole walker cheetah)
TASKS=(swingup balance walk run)

IDX="${SLURM_ARRAY_TASK_ID:-0}"
DOMAIN="${DOMAINS[$IDX]}"
TASK="${TASKS[$IDX]}"

USER_SCRATCH="/scratch/${USER}/wmodel"
RUN_DIR="${USER_SCRATCH}/runs/gate_${DOMAIN}_${TASK}"
ENV_NAME="${ENV_NAME:-wmfd}"
REPO_DIR="${REPO_DIR:-${HOME}/WModel}"

mkdir -p "${USER_SCRATCH}/logs" "${RUN_DIR}"

echo "=== array ${SLURM_ARRAY_JOB_ID}_${IDX} on $(hostname) at $(date -Is) ==="
echo "task: ${DOMAIN}/${TASK}"
echo "run dir: ${RUN_DIR}"

# --- Lmod init -------------------------------------------------------------
# `bash script.sh` is a non-interactive subshell: `module` and `conda` are
# shell functions from init files and are NOT exported.
for init in /usr/share/lmod/lmod/init/bash /etc/profile.d/modules.sh \
            /usr/share/Modules/init/bash /opt/apps/lmod/lmod/init/bash; do
    [ -f "$init" ] && source "$init" && break
done

module load anaconda3/2024.06
module load cuda/12.8.0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

# --- Environment health ----------------------------------------------------
# /scratch reaps by atime and gutted a conda env between two TinyLM runs:
# __pycache__ survived, .py sources did not. The env LOOKS present and the
# interpreter dies at startup. Existence is not health.
if ! python -c "import encodings" 2>/dev/null; then
    echo "FATAL: conda env '${ENV_NAME}' is gutted (scratch purge). Rebuild it." >&2
    exit 1
fi

# Driver is 570.x, so torch must be cu128. A cu130 wheel imports cleanly and
# then reports is_available() == False, wasting the whole allocation.
python - <<'PYCHECK'
import sys
import torch
print(f"torch {torch.__version__}  cuda_available={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    print("FATAL: torch cannot see CUDA — wrong wheel (need cu128 for driver 570.x)",
          file=sys.stderr)
    sys.exit(1)
print(f"device: {torch.cuda.get_device_name(0)}")
PYCHECK

# gpu:a100:1 draws a 40GB *or* an 80GB card; the gres name does not distinguish
# them. Log which one we got — a job that always worked can OOM on the draw.
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

cd "${REPO_DIR}"

# --- Run, with the signal actually forwarded -------------------------------
# `--signal=B:` reaches the batch SHELL, not python. TinyLM lost 9 days and 17
# segments to a handler that never got there.
python -u scripts/run_validation_gate.py \
    --env dmc \
    --domain "${DOMAIN}" \
    --task "${TASK}" \
    --members "${MEMBERS:-5}" \
    --steps "${STEPS:-5000}" \
    --eval-rollouts "${EVAL_ROLLOUTS:-1000}" \
    --out "${RUN_DIR}" &
TRAIN_PID=$!

forward_term() {
    echo "SIGTERM at $(date -Is); forwarding to python (pid ${TRAIN_PID})"
    kill -TERM "${TRAIN_PID}" 2>/dev/null || true
}
trap forward_term TERM

set +e
wait "${TRAIN_PID}"
STATUS=$?
while kill -0 "${TRAIN_PID}" 2>/dev/null; do sleep 2; done
set -e

echo "=== ${DOMAIN}/${TASK} exited ${STATUS} at $(date -Is) ==="

# Deliberately NOT `|| echo "done"`. Masking a crash as success, combined with
# chained submission, produced a silent infinite crash loop on TinyLM.
exit "${STATUS}"
