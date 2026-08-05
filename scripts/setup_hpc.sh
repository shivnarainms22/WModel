#!/bin/bash
# One-time environment setup on Northeastern Explorer.
#
# RUN THIS INSIDE AN srun ALLOCATION, NOT ON THE LOGIN NODE:
#
#   srun --partition=short --time=1:00:00 --cpus-per-task=4 --mem=16G --pty bash
#   bash ~/WModel/scripts/setup_hpc.sh
#
# The login node SIGKILLs processes that use too much RAM, and `conda create`
# gets killed mid-extraction. That is not a hypothetical — it happened during
# TinyLM setup.
#
# Idempotent: safe to re-run. It rebuilds the env if it is missing OR gutted.

set -euo pipefail

ENV_NAME="${ENV_NAME:-wmfd}"
REPO_DIR="${REPO_DIR:-${HOME}/WModel}"

# A comment in capitals did not stop this being run on a login node, where conda
# create is SIGKILLed at ~85% of package extraction and leaves a half-built env
# that then reports "Could not find conda environment". So it is a guard now.
if [[ -z "${SLURM_JOB_ID:-}" && -z "${ALLOW_LOGIN_NODE:-}" ]]; then
    cat >&2 <<'MSG'
REFUSING: no SLURM allocation detected.

`conda create` needs more RAM than a login node allows and is SIGKILLed partway
through extraction, leaving an env that looks absent. Get an allocation first:

  srun --partition=short --time=1:00:00 --cpus-per-task=4 --mem=16G --pty bash
  bash ~/WModel/scripts/setup_hpc.sh

Set ALLOW_LOGIN_NODE=1 to override, if you are certain.
MSG
    exit 1
fi

echo "=== WModel cluster setup on $(hostname) ==="

for init in /usr/share/lmod/lmod/init/bash /etc/profile.d/modules.sh \
            /usr/share/Modules/init/bash /opt/apps/lmod/lmod/init/bash; do
    [ -f "$init" ] && source "$init" && break
done

module load anaconda3/2024.06
module load cuda/12.8.0

# Deliberately do NOT force MUJOCO_GL here. Setup runs on a CPU node where the
# default GLFW backend degrades to a harmless warning and dm_control imports
# fine (proven: 31/31 dmc tests passed). osmesa hard-fails (lib absent) and egl
# needs a GPU. The GPU job sets MUJOCO_GL=egl for its own node.
source "$(conda info --base)/etc/profile.d/conda.sh"

# Caches go to /scratch ($HOME quota is tight), but the ENV stays in $HOME.
# /scratch reaps by atime and gutted a TinyLM conda env between two runs —
# __pycache__ survived, .py sources vanished, and the interpreter died at
# startup. Caches are disposable; the env is not.
mkdir -p "/scratch/${USER}/WModel"
if [ ! -L "${HOME}/.cache" ]; then
    mkdir -p "/scratch/${USER}/.cache"
    [ -d "${HOME}/.cache" ] && mv "${HOME}/.cache" "/scratch/${USER}/.cache.bak" || true
    ln -sfn "/scratch/${USER}/.cache" "${HOME}/.cache"
    echo "relocated ~/.cache to /scratch"
fi

# Existence is not health: check the interpreter actually works before trusting
# an env that already exists.
NEEDS_BUILD=1
if conda env list | grep -qE "^${ENV_NAME}\s"; then
    if conda run -n "${ENV_NAME}" python -c "import encodings" >/dev/null 2>&1; then
        echo "env '${ENV_NAME}' exists and is healthy"
        NEEDS_BUILD=0
    else
        echo "env '${ENV_NAME}' exists but is GUTTED — removing and rebuilding"
        conda env remove -n "${ENV_NAME}" -y
    fi
fi

if [ "${NEEDS_BUILD}" -eq 1 ]; then
    # ~/.conda is a symlink to /scratch on this cluster, and /scratch reaps by
    # atime -- it deleted the envs directory outright, after which `conda create`
    # fails with NotWritableError on a path that simply does not exist. That reads
    # like a permissions or quota problem and is neither. Recreate the tree first.
    CONDA_ROOT="$(readlink -f "${HOME}/.conda" 2>/dev/null || echo "${HOME}/.conda")"
    if [[ ! -d "${CONDA_ROOT}/envs" || ! -d "${CONDA_ROOT}/pkgs" ]]; then
        echo "conda tree missing under ${CONDA_ROOT} (scratch reap?) -- recreating"
        mkdir -p "${CONDA_ROOT}/envs" "${CONDA_ROOT}/pkgs"
    fi

    echo "creating env '${ENV_NAME}'..."
    conda create -n "${ENV_NAME}" python=3.11 -y
fi

conda activate "${ENV_NAME}"

# Force the env's Python to the front of PATH. `module load anaconda` prepends
# base conda, which can shadow the env EVEN AFTER conda activate — so pip would
# install into base instead. Learned on DiffMamba.
export PATH="${HOME}/.conda/envs/${ENV_NAME}/bin:${PATH}"
echo "python: $(which python)"

# Driver on Explorer is 570.x -> cu128. A cu130 wheel imports cleanly and then
# reports is_available() == False, silently wasting every GPU allocation.
echo "installing torch (cu128 — required for driver 570.x)..."
pip install -q --upgrade pip
pip install -q torch --index-url https://download.pytorch.org/whl/cu128

echo "installing project + cluster extras..."
cd "${REPO_DIR}"
pip install -q -e ".[dev,cluster]"

echo
echo "=== verification ==="
python -c "import encodings; print('interpreter: OK')"
python -c "import numpy, sklearn, mujoco; print('numpy/sklearn/mujoco: OK')"
python -c "import dm_control; from dm_control import suite; print(f'dm_control: OK, {len(suite.ALL_TASKS)} tasks')"
python -c "import torch; print(f'torch {torch.__version__}  cuda_available={torch.cuda.is_available()}')"

echo
# Single quotes: backticks inside DOUBLE quotes are command substitution, so
# this line previously tried to execute `short` as a command.
echo 'NOTE: cuda_available is expected to be False here — the `short` partition'
echo "has no GPU. It is verified again inside the GPU job before any training."
echo
echo "running the CPU test suite..."
python -m pytest -m "not gpu and not dmc" -q 2>&1 | tail -3

echo
echo "running the dm_control tests (these have NEVER executed before — dm_control"
echo "cannot be installed on the Windows dev laptop, so this is first contact):"
python -m pytest -m dmc -q 2>&1 | tail -15

echo
echo "=== setup complete ==="
echo "Next:  cd ${REPO_DIR} && bash scripts/submit_hpc.sh 0"
