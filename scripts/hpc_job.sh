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
#   SEED           replication seed         (default 0)

#SBATCH --partition=gpu
#SBATCH --time=7:50:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
# Measured, not guessed: MaxRSS across array 8853412 was 1.4-2.4G on the
# 5-member/5000-step/1000-rollout production config. 48G made the scheduler hunt
# for a hole six times larger than anything the job has ever touched. 16G keeps
# roughly 7x headroom over the observed peak; raise it deliberately if a config
# grows (pixel observations will).
#SBATCH --mem=16G
#SBATCH --requeue
#SBATCH --signal=B:SIGTERM@180

set -euo pipefail
USER="${USER:-$(whoami)}"
HOME="${HOME:-/home/${USER}}"

SCRATCH="/scratch/${USER}"
REPO="${HOME}/WModel"
LOG_DIR="${SCRATCH}/WModel/logs"

# One DMC task per array index — independent results, not shards of one result.
#
# Indices 0-3 are the original four. Indices 4-11 were added to characterise
# *task-dependence*, which is the finding the first four could only hint at: the
# pooled-vs-step-controlled confound was 42-76% on cheetah/run and negligible on
# the other three, and four tasks cannot tell you how often that happens.
#
# Chosen to span state dimensionality (2 -> 24), smooth vs contact dynamics, and
# stable vs chaotic, rather than to add volume:
#
#   4  pendulum/swingup    2-dim, the simplest dynamics in the suite
#   5  reacher/easy        4-dim, goal-directed, near-trivial to model
#   6  ball_in_cup/catch   8-dim, contact discontinuity
#   7  finger/spin         6-dim, contact with a free object
#   8  walker/stand        18-dim, THE CONTROL — see below
#   9  hopper/hop          14-dim, contact-rich and unstable
#  10  acrobot/swingup     4-dim, chaotic and underactuated; hardest to model
#  11  fish/swim           24-dim, high-dimensional but smooth
#
# walker/stand is the designed comparison, not filler. walker/walk is the one task
# where reconstruction_error inverts and conformal_latent fails, and we cannot say
# whether that is a property of the *body* or of the *task*. walker/stand shares
# the body and changes the task. If the inversion follows the body it appears in
# both; if it follows the task it appears in neither. cartpole/balance vs swingup
# already gives the same contrast on a body where nothing anomalous happens.
DOMAINS=(cartpole cartpole walker cheetah pendulum reacher ball_in_cup finger walker hopper acrobot fish)
TASKS=(swingup balance walk run swingup easy catch spin stand hop swingup swim)
IDX="${SLURM_ARRAY_TASK_ID:-0}"
DOMAIN="${DOMAINS[$IDX]}"
TASK="${TASKS[$IDX]}"

# Seed is part of a run's identity. Without it a replication lands on the
# previous one's directory and the config done-check refuses the job rather than
# running it -- replications have to coexist, not compete for one path.
SEED="${SEED:-0}"
RUN_NAME="gate_${DOMAIN}_${TASK}_s${SEED}"
RUN_DIR="${SCRATCH}/WModel/runs/${RUN_NAME}"
mkdir -p "${RUN_DIR}" "${LOG_DIR}"

echo "=== ${RUN_NAME} | job ${SLURM_JOB_ID} | array idx ${IDX} | $(date) ==="
echo "  task      : ${DOMAIN}/${TASK}"
echo "  members   : ${MEMBERS:-5}"
echo "  steps     : ${STEPS:-5000}"
# Every override the job accepts is echoed. FREE_NATS was missing, and after
# the 2026-07-28 cartpole reruns there was no way to confirm from the log which
# floor had actually been used -- it had to be inferred from the total loss.
echo "  free_nats : ${FREE_NATS:-1.0}"
echo "  seed      : ${SEED}"
echo "  rollouts  : ${EVAL_ROLLOUTS:-1000}"
echo "  run_dir   : ${RUN_DIR}"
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

# The done-check must key on the CONFIG that produced the results, not on the
# file merely existing. RUN_DIR is named for the task alone, so a 2-member
# 500-step probe used to satisfy the check for the 5-member 5000-step
# production job on the same task: the job exited 0 and left probe numbers
# labelled as production. Hit on 2026-07-24 with array 8686887_0.
if [[ -f "${RUN_DIR}/results.json" ]]; then
    VERDICT=$(MEMBERS="${MEMBERS:-5}" STEPS="${STEPS:-5000}" \
              FREE_NATS="${FREE_NATS:-1.0}" EVAL_ROLLOUTS="${EVAL_ROLLOUTS:-1000}" \
              SEED="${SEED}" \
              python - "${RUN_DIR}/results.json" <<'PYEOF'
import json
import os
import sys

want = {
    "members": int(os.environ["MEMBERS"]),
    "steps": int(os.environ["STEPS"]),
    "free_nats": float(os.environ["FREE_NATS"]),
    "eval_rollouts": int(os.environ["EVAL_ROLLOUTS"]),
    "seed": int(os.environ["SEED"]),
}
try:
    with open(sys.argv[1], encoding="utf-8") as handle:
        payload = json.load(handle)
except Exception as exc:  # unreadable results are not completed results
    print(f"MISMATCH results.json is unreadable ({exc})")
    raise SystemExit(0)

# Runs from before provenance stored a bare list of rows. Their scale cannot be
# recovered, and the member checkpoints beside them would be resumed under
# whatever free_nats produced them, so they are refused rather than reused.
provenance = payload.get("provenance") if isinstance(payload, dict) else None
if not provenance:
    print("MISMATCH results.json predates provenance, so its config is unknown")
    raise SystemExit(0)

differs = [
    f"{key} on disk={provenance.get(key)!r} requested={value!r}"
    for key, value in want.items()
    if provenance.get(key) != value
]
print("DONE" if not differs else "MISMATCH " + "; ".join(differs))
PYEOF
)

    case "${VERDICT}" in
        DONE)
            echo "results.json matches the requested config — nothing to do."
            exit 0
            ;;
        *)
            # Never overwritten in place: member_N/checkpoint.pt would be
            # RESUMED, so a model partly trained under a different free_nats
            # carries into the new run and the loss curve blends two configs.
            echo "ERROR: ${RUN_DIR} holds results this job cannot claim." >&2
            echo "  ${VERDICT#MISMATCH }" >&2
            echo "Clear it before rerunning:  rm -rf ${RUN_DIR}" >&2
            exit 1
            ;;
    esac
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
    --seed "${SEED}" \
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
