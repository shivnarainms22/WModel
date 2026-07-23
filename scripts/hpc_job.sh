#!/usr/bin/env bash
# SLURM job script for WModel on Northeastern Explorer (gpu partition, 8h limit).
# Do NOT run directly. Submit via scripts/submit_hpc.sh, which sets --array.
#
# Follows the DiffMamba/TinyLM house pattern. Deviation worth knowing: this does
# NOT pre-emptively chain segments. The gate run is ~1h for 15-50M models on
# state vectors, so it fits one segment comfortably; --requeue plus resumable
# training covers preemption. No chain means no infinite-chain failure mode, so
# the loop-breaker those projects needed is not carried over.
#
# One DMC task per array element. Elements are independent: the quota is four
# QUEUED jobs, not four simultaneous cards, so they run as GPUs free up and any
# single one is a complete result on its own.
#
# Env vars injected by submit_hpc.sh:
#   MEMBERS        ensemble size            (default 5)
#   STEPS          training steps per member(default 5000)
#   EVAL_ROLLOUTS  paired rollouts          (default 1000)
#   FREE_NATS      KL floor                 (default 1.0)

#SBATCH --partition=gpu
#SBATCH --time=7:50:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --requeue
#SBATCH --signal=B:SIGTERM@180

set -euo pipefail
USER="${USER:-$(whoami)}"
HOME="${HOME:-/home/${USER}}"

SCRATCH="/scratch/${USER}"
REPO="${HOME}/WModel"
LOG_DIR="${SCRATCH}/WModel/logs"

# One DMC task per array index — independent results, not shards of one result.
DOMAINS=(cartpole cartpole walker cheetah)
TASKS=(swingup balance walk run)
IDX="${SLURM_ARRAY_TASK_ID:-0}"
DOMAIN="${DOMAINS[$IDX]}"
TASK="${TASKS[$IDX]}"

RUN_NAME="gate_${DOMAIN}_${TASK}"
RUN_DIR="${SCRATCH}/WModel/runs/${RUN_NAME}"
mkdir -p "${RUN_DIR}" "${LOG_DIR}"

echo "=== ${RUN_NAME} | job ${SLURM_JOB_ID} | array idx ${IDX} | $(date) ==="
echo "  task    : ${DOMAIN}/${TASK}"
echo "  members : ${MEMBERS:-5}"
echo "  steps   : ${STEPS:-5000}"
echo "  run_dir : ${RUN_DIR}"
echo

# ---------- environment ----------

# Module system is not active in a SLURM batch env by default: `module` and
# `conda` are shell functions from init files and are NOT exported.
for _mod_init in \
    /usr/share/lmod/lmod/init/bash \
    /etc/profile.d/modules.sh \
    /usr/share/Modules/init/bash \
    /opt/apps/lmod/lmod/init/bash; do
    [[ -f "$_mod_init" ]] && { source "$_mod_init"; break; }
done
unset _mod_init

module load anaconda3/2024.06 cuda/12.8.0

# Headless GPU node. We never render — DMC gives state vectors only — but
# dm_control still builds a renderer at import. EGL is the right backend here:
# libEGL ships with the NVIDIA driver, so it works on a GPU node with no X11.
# (osmesa needs a software-GL lib that isn't installed and hard-fails at import;
# GLFW needs an X display. Neither fits a headless GPU node.)
export MUJOCO_GL=egl
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate wmfd

# Force the env's Python to the front of PATH. `module load anaconda` prepends
# base conda, which can shadow the env EVEN AFTER conda activate. Learned on
# DiffMamba; makes the right interpreter explicit rather than hoped-for.
export PATH="${HOME}/.conda/envs/wmfd/bin:${PATH}"

# /scratch reaps by atime and gutted a TinyLM conda env between two runs:
# __pycache__ survived, .py sources vanished, env looked present, interpreter
# died at startup. Existence is not health.
python -c "import encodings" 2>/dev/null || {
    echo "FATAL: conda env 'wmfd' is gutted (scratch purge). Re-run scripts/setup_hpc.sh." >&2
    exit 1
}

# Driver is 570.x -> torch must be cu128. A cu130 wheel imports cleanly and then
# reports is_available() == False, silently wasting the whole allocation.
python - <<'PYCHECK' || exit 1
import sys, torch
print(f"  torch {torch.__version__}  cuda_available={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    print("FATAL: torch cannot see CUDA — wrong wheel (need cu128)", file=sys.stderr)
    sys.exit(1)
print(f"  device: {torch.cuda.get_device_name(0)}")
PYCHECK

# gpu:a100:1 draws a 40GB *or* an 80GB card; the gres name does not distinguish
# them. Log the draw — a job that always worked can OOM purely on which it got.
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ---------- early exit if already done ----------
# Matters under --requeue: a preempted-then-requeued job must not redo finished
# work, and per-member training already resumes from its own checkpoint.

if [[ -f "${RUN_DIR}/results.json" ]]; then
    echo "results.json already present for ${RUN_NAME} — nothing to do."
    exit 0
fi

# ---------- run ----------

cd "${REPO}"

python -u scripts/run_validation_gate.py \
    --env dmc \
    --domain "${DOMAIN}" \
    --task "${TASK}" \
    --members "${MEMBERS:-5}" \
    --steps "${STEPS:-5000}" \
    --eval-rollouts "${EVAL_ROLLOUTS:-1000}" \
    --free-nats "${FREE_NATS:-1.0}" \
    --out "${RUN_DIR}" &
TRAIN_PID=$!

# `--signal=B:` reaches the batch SHELL, not python. TinyLM lost 9 days and 17
# segments to a handler that never got there.
forward_term() {
    echo "SIGTERM at $(date -Is); forwarding to python (pid ${TRAIN_PID})"
    kill -TERM "${TRAIN_PID}" 2>/dev/null || true
}
trap forward_term TERM

set +e
wait "${TRAIN_PID}"
TRAIN_RC=$?
while kill -0 "${TRAIN_PID}" 2>/dev/null; do sleep 2; done
set -e

if [[ "${TRAIN_RC}" -ne 0 ]]; then
    echo "Run exited ${TRAIN_RC} (a SIGTERM checkpoint save at wall time is normal)."
fi

echo
echo "=== ${RUN_NAME} | job ${SLURM_JOB_ID} done at $(date) | rc=${TRAIN_RC} ==="

# Deliberately NOT `|| echo done`. Masking a crash as success is how TinyLM got
# a silent infinite crash loop.
exit "${TRAIN_RC}"
