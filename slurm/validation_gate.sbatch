#!/bin/bash
#SBATCH --job-name=wmfd-gate
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=07:50:00
#SBATCH --requeue
#SBATCH --signal=B:SIGTERM@180
#SBATCH --output=/scratch/%u/wmodel/logs/%x-%j.out
#SBATCH --error=/scratch/%u/wmodel/logs/%x-%j.err

# Validation gate on Northeastern Explorer.
#
# Every choice below traces to a mistake made on TinyLM, DiffMamba, or
# Parameter Golf. Do not "simplify" any of them without reading the note.
#
#  * gpu:a100:1 — Explorer has NO H100s on the `gpu` partition (H200 and A100
#    only; H100x4 exists solely on `sharing`). More importantly the account has
#    hit a 1-GPU-at-a-time quota before; asking for 4 risks QOSMaxGRESPerJob and
#    a job that never schedules. WModel's models are 15-50M params on state
#    vectors, so one card is genuinely sufficient — this is not a compromise.
#  * 07:50:00 — the `gpu` partition cap is 8h. Requesting exactly 8h leaves no
#    margin for the SIGTERM handler to finish writing a checkpoint.
#  * SIGTERM trap that FORWARDS — `--signal=B:` sends to the batch *shell*, not
#    the python child. TinyLM lost 9 days and 17 segments to a handler that
#    never reached python. Training must run in the background with an explicit
#    trap and wait.
#  * python -u — buffered stdout means a batch job looks dead for its first
#    ~4KB of output.

set -euo pipefail

USER_SCRATCH="/scratch/${USER}/wmodel"
RUN_DIR="${RUN_DIR:-${USER_SCRATCH}/runs/validation_gate}"
ENV_NAME="${ENV_NAME:-wmfd}"
REPO_DIR="${REPO_DIR:-${HOME}/WModel}"

mkdir -p "${USER_SCRATCH}/logs" "${RUN_DIR}"

echo "=== job ${SLURM_JOB_ID} on $(hostname) at $(date -Is) ==="
echo "repo: ${REPO_DIR}"
echo "run dir: ${RUN_DIR}"

# --- Lmod init -------------------------------------------------------------
# `bash script.sh` runs a non-interactive subshell where `module` and `conda`
# are undefined — they are shell functions from init files, not exported.
for init in /usr/share/lmod/lmod/init/bash /etc/profile.d/modules.sh \
            /usr/share/Modules/init/bash /opt/apps/lmod/lmod/init/bash; do
    [ -f "$init" ] && source "$init" && break
done

module load anaconda3/2024.06
module load cuda/12.8.0

# `conda activate` from a fresh non-interactive shell errors without this.
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

# --- Environment health ----------------------------------------------------
# /scratch reaps by atime and gutted a conda env between two runs on TinyLM:
# __pycache__ survived, .py sources did not. The env LOOKS present and the
# interpreter dies at startup. Existence is not health.
if ! python -c "import encodings" 2>/dev/null; then
    echo "FATAL: conda env '${ENV_NAME}' is gutted (scratch purge). Rebuild it." >&2
    exit 1
fi

# Driver on Explorer is 570.x, so torch must be cu128. A cu130 wheel imports
# cleanly and then reports is_available() == False, wasting the whole allocation.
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

# gpu:a100:1 draws a 40GB *or* an 80GB card — the gres name does not
# distinguish them. Log which one we got; a job that always worked can OOM
# purely because of the draw.
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

cd "${REPO_DIR}"

# --- Run, with the signal actually forwarded -------------------------------
python -u scripts/run_validation_gate.py \
    --env dmc \
    --domain "${DOMAIN:-cartpole}" \
    --task "${TASK:-swingup}" \
    --members "${MEMBERS:-5}" \
    --steps "${STEPS:-5000}" \
    --eval-rollouts "${EVAL_ROLLOUTS:-1000}" \
    --out "${RUN_DIR}" &
TRAIN_PID=$!

forward_term() {
    echo "SIGTERM received at $(date -Is); forwarding to python (pid ${TRAIN_PID})"
    kill -TERM "${TRAIN_PID}" 2>/dev/null || true
}
trap forward_term TERM

# `wait` returns immediately when a trap fires, so loop until the child is gone.
set +e
wait "${TRAIN_PID}"
STATUS=$?
while kill -0 "${TRAIN_PID}" 2>/dev/null; do sleep 2; done
set -e

echo "=== python exited ${STATUS} at $(date -Is) ==="

# Deliberately NOT `|| echo "done"`. Masking a crash as success, combined with
# pre-emptive chain submission, produced a silent infinite crash loop on TinyLM.
exit "${STATUS}"
