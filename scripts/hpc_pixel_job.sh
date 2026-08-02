#!/usr/bin/env bash
# SLURM job for the WModel ViZDoom pixel arm on Northeastern Explorer.
# Do NOT run directly. Submit via scripts/submit_pixel.sh, which sets --array.
#
# One scenario per array element. Elements are independent: the quota is four
# QUEUED jobs, not four simultaneous cards, so they run as GPUs free up and any
# single one is a complete result on its own.
#
# Env vars injected by submit_pixel.sh:
#   STEPS               training steps          (default 5000)
#   TRAIN_TRAJECTORIES  rollouts collected      (default 2000)
#   TRAIN_HORIZON       steps per trajectory    (default 400)
#   EVAL_ROLLOUTS       paired rollouts         (default 1000)
#   FREE_NATS           KL floor                (default 1.0)
#   SEED                replication seed        (default 0)

#SBATCH --partition=gpu
#SBATCH --time=7:50:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
# 32G, NOT the 16G the DMC job uses. That number was right-sized against a
# state-vector buffer whose MaxRSS was 1.4-2.4G. This one holds 2000x400 uint8
# frames -- 9.8 GB of replay before the model, CUDA context or the eval traces.
# Inheriting 16G here would OOM after the collection phase, an hour in.
#SBATCH --mem=32G
#SBATCH --requeue
#SBATCH --signal=B:SIGTERM@180

set -euo pipefail
USER="${USER:-$(whoami)}"
HOME="${HOME:-/home/${USER}}"

SCRATCH="/scratch/${USER}"
REPO="${HOME}/WModel"
LOG_DIR="${SCRATCH}/WModel/logs"

SCENARIOS=(basic defend_the_center my_way_home)
IDX="${SLURM_ARRAY_TASK_ID:-0}"
SCENARIO="${SCENARIOS[$IDX]}"

SEED="${SEED:-0}"
RUN_NAME="pixel_${SCENARIO}_s${SEED}"
RUN_DIR="${SCRATCH}/WModel/runs/${RUN_NAME}"
mkdir -p "${RUN_DIR}" "${LOG_DIR}"

echo "=== ${RUN_NAME} | job ${SLURM_JOB_ID} | array idx ${IDX} | $(date) ==="
echo "  scenario     : ${SCENARIO}"
echo "  steps        : ${STEPS:-5000}"
echo "  trajectories : ${TRAIN_TRAJECTORIES:-2000} x ${TRAIN_HORIZON:-400}"
echo "  free_nats    : ${FREE_NATS:-1.0}"
echo "  seed         : ${SEED}"
echo "  rollouts     : ${EVAL_ROLLOUTS:-1000}"
echo "  run_dir      : ${RUN_DIR}"
echo

# ---------- environment ----------

# `module` and `conda` are shell functions from init files and are NOT exported
# into a batch environment.
for _mod_init in \
    /usr/share/lmod/lmod/init/bash \
    /etc/profile.d/modules.sh \
    /usr/share/Modules/init/bash \
    /opt/apps/lmod/lmod/init/bash; do
    [[ -f "$_mod_init" ]] && { source "$_mod_init"; break; }
done
unset _mod_init

module load anaconda3/2024.06 cuda/12.8.0

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate wmfd

# `module load anaconda` prepends base conda, which can shadow the env EVEN
# AFTER conda activate.
export PATH="${HOME}/.conda/envs/wmfd/bin:${PATH}"

# /scratch reaps by atime and has gutted a conda env between runs: __pycache__
# survives, .py sources vanish, the env looks present and the interpreter dies.
python -c "import encodings" 2>/dev/null || {
    echo "FATAL: conda env 'wmfd' is gutted (scratch purge). Re-run scripts/setup_hpc.sh." >&2
    exit 1
}

# ViZDoom is headless here -- set_window_visible(False), no X display and no EGL
# needed, unlike dm_control. Failing this import 40 minutes into a job after the
# collection phase would waste the whole allocation, so assert it up front.
python - <<'PYCHECK' || exit 1
import sys
try:
    import vizdoom, os
except Exception as exc:
    print(f"FATAL: vizdoom unavailable: {exc}", file=sys.stderr)
    print("Install it in the env:  pip install vizdoom pillow scipy", file=sys.stderr)
    sys.exit(1)
print(f"  vizdoom {vizdoom.__version__}  scenarios={os.path.isdir(vizdoom.scenarios_path)}")
PYCHECK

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

# gpu:a100:1 draws a 40GB *or* an 80GB card; the gres name does not distinguish.
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ---------- early exit if already done ----------
# The done-check keys on the CONFIG that produced the results, not on the file
# merely existing: a small probe once satisfied the check for a production job on
# the same task and exited 0, leaving probe numbers labelled production.

if [[ -f "${RUN_DIR}/results.json" ]]; then
    VERDICT=$(STEPS="${STEPS:-5000}" FREE_NATS="${FREE_NATS:-1.0}" \
              EVAL_ROLLOUTS="${EVAL_ROLLOUTS:-1000}" SEED="${SEED}" \
              TRAIN_TRAJECTORIES="${TRAIN_TRAJECTORIES:-2000}" \
              python - "${RUN_DIR}/results.json" <<'PYEOF'
import json
import os
import sys

want = {
    "steps": int(os.environ["STEPS"]),
    "free_nats": float(os.environ["FREE_NATS"]),
    "eval_rollouts": int(os.environ["EVAL_ROLLOUTS"]),
    "seed": int(os.environ["SEED"]),
    "train_trajectories": int(os.environ["TRAIN_TRAJECTORIES"]),
}
try:
    with open(sys.argv[1], encoding="utf-8") as handle:
        payload = json.load(handle)
except Exception as exc:
    print(f"MISMATCH results.json is unreadable ({exc})")
    raise SystemExit(0)

provenance = payload.get("provenance") if isinstance(payload, dict) else None
if not provenance:
    print("MISMATCH results.json predates provenance, so its config is unknown")
    raise SystemExit(0)

# A run whose model never learned is not a completed run, whatever its config
# says. Redoing it is the correct response to finding one on disk.
if not provenance.get("training_gate_passed", False):
    print("MISMATCH the stored run failed its training gate")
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
            # Never overwritten in place: model/checkpoint.pt would be RESUMED,
            # carrying a model partly trained under a different config into the
            # new run and blending two configs in one loss curve.
            echo "ERROR: ${RUN_DIR} holds results this job cannot claim." >&2
            echo "  ${VERDICT#MISMATCH }" >&2
            echo "Clear it before rerunning:  rm -rf ${RUN_DIR}" >&2
            exit 1
            ;;
    esac
fi

# ---------- run ----------

cd "${REPO}"

python -u scripts/run_pixel_arm.py \
    --scenario "${SCENARIO}" \
    --seed "${SEED}" \
    --steps "${STEPS:-5000}" \
    --train-trajectories "${TRAIN_TRAJECTORIES:-2000}" \
    --train-horizon "${TRAIN_HORIZON:-400}" \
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
    echo "Run exited ${TRAIN_RC}. Note rc=1 also means the TRAINING GATE FAILED:"
    echo "  the model did not beat predicting the mean frame, so the detector"
    echo "  table in this log is measuring an untrained model, not detectors."
fi

echo
echo "=== ${RUN_NAME} | job ${SLURM_JOB_ID} done at $(date) | rc=${TRAIN_RC} ==="

# Deliberately NOT `|| echo done`. Masking a crash as success is how TinyLM got a
# silent infinite crash loop.
exit "${TRAIN_RC}"
