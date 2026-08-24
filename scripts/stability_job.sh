#!/bin/bash
# Fitting-stability sweep for supervised_lead. CPU only -- no GPU, no GPU quota.
#
# Deliberately NOT a job array. The quota is four queued JOBS and array elements
# count individually (scripts/submit_hpc.sh:19), so --array=0-17 is eighteen jobs
# and gets rejected; %N throttling does not help, because it caps RUNNING
# elements, not submitted ones. The whole sweep is ~1-3h against short's 2-day
# cap, so it fits in one job.
#
# "Every job must be independently valuable" is satisfied by incremental output
# rather than by independent elements: each run dir's stability.json is written
# as it finishes and an already-finished dir is skipped, so a killed or requeued
# job resumes instead of restarting and loses nothing.
#
#   sbatch scripts/stability_job.sh
#
# Env overrides:
#   FOLD_SEEDS  comma list, `none` = the original round-robin (default none,0,1,2)
#   TREE_SEEDS  comma list of ints                            (default 0,1,2,3)
#   LEAD_TIME   lead time to evaluate at                      (default 5)
#   OUT_NAME    output filename per run dir                   (default stability.json)
#   RUN_GLOB    which run dirs to sweep, space-separated      (default gate_*)
#               e.g. RUN_GLOB='gate_finger_spin_s* gate_hopper_hop_s*'
#               NOT a brace list -- see the expansion note below.

#SBATCH --partition=short
#SBATCH --job-name=wmfd-stability
# short caps at 2 days. The measured estimate is 1.2-3.2h for an 18x(4x4) sweep
# (spec section 10), so 12h is ~4x margin and still far inside the cap. Refine
# from Task 9's measurement rather than trusting this number.
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
# Measured, not guessed: MaxRSS was 642980K (~628MB) for one run dir on
# gate_cartpole_swingup_s0, job 9550844. 4G is ~6x headroom and schedules faster
# than the 32G this originally requested on a guess.
#SBATCH --mem=4G
#SBATCH --requeue
# No --output directive on purpose. Slurm creates the log file BEFORE the script
# runs, so pointing it at a directory this script only creates later would make
# the job fail to start at all. hpc_job.sh takes the same default.

set -euo pipefail

SCRATCH="/scratch/${USER}"
RUNS="${SCRATCH}/WModel/runs"
mkdir -p "${SCRATCH}/WModel/logs"

FOLD_SEEDS="${FOLD_SEEDS:-none,0,1,2}"
TREE_SEEDS="${TREE_SEEDS:-0,1,2,3}"
LEAD_TIME="${LEAD_TIME:-5}"
# Both the skip-check and --out key on this, so a reference-only pass
# (OUT_NAME=stability_ref.json) does not make a later grid pass skip every run
# dir as "already done". Two different sweeps must not compete for one filename.
OUT_NAME="${OUT_NAME:-stability.json}"
# Restricts which run dirs are swept. A fitting grid costs >30min per fit, so
# running it on all 18 dirs is ~24h of mostly-uninformative work: the grid only
# changes a conclusion where the margin is close to the across-seed range. Set
# e.g. RUN_GLOB='gate_walker_walk_s*' to target that case.
RUN_GLOB="${RUN_GLOB:-gate_*}"

echo "=== stability sweep | job ${SLURM_JOB_ID:-local} | $(date) ==="
echo "  node       : $(hostname)"
echo "  runs root  : ${RUNS}"
echo "  fold_seeds : ${FOLD_SEEDS}"
echo "  tree_seeds : ${TREE_SEEDS}"
echo "  lead_time  : ${LEAD_TIME}"
echo "  out_name   : ${OUT_NAME}"
echo "  run_glob   : ${RUN_GLOB}"
echo

# ---------- environment ----------

# `module` and `conda` are shell functions from init files and are NOT exported,
# so a batch shell has neither.
for _mod_init in \
    /usr/share/lmod/lmod/init/bash \
    /etc/profile.d/modules.sh \
    /usr/share/Modules/init/bash \
    /opt/apps/lmod/lmod/init/bash; do
    [[ -f "$_mod_init" ]] && { source "$_mod_init"; break; }
done
unset _mod_init

# No cuda module and no MUJOCO_GL: this job reads cached traces and rolls no
# models, so it needs neither a GPU nor a renderer. That is the whole point of
# rescoring rather than re-running.
module load anaconda3/2024.06

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate wmfd

# module load anaconda prepends base conda, which can shadow the env even after
# activate. Learned on DiffMamba.
export PATH="${HOME}/.conda/envs/wmfd/bin:${PATH}"

# /scratch reaps by atime and gutted a TinyLM conda env between two runs:
# __pycache__ survived, .py sources vanished, the env looked present and the
# interpreter died at startup. Existence is not health.
python -c "import encodings" 2>/dev/null || {
    echo "FATAL: conda env 'wmfd' is gutted (scratch purge). Re-run scripts/setup_hpc.sh." >&2
    exit 1
}

# Pinned rather than left to the scheduler so a rerun is reproducible: the fits
# are threaded, and a differing thread count is one more way for a refit to stop
# matching the stored number that Task 11 checks it against.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

python -c "import sklearn, numpy; print(f'sklearn {sklearn.__version__} numpy {numpy.__version__}')"
echo

# ---------- sweep ----------

# Glob rather than a hardcoded list: `gate_*` is the DMC arm and excludes the
# three `pixel_*` dirs by construction (they are n=1 per scenario and have a
# different competitor set -- spec section 10). It also picks up new seed
# replicates automatically, which is how the world-model-seed axis is meant to
# land: as more run dirs, with no change here.
# RUN_GLOB may hold SEVERAL space-separated patterns. A brace list will NOT work
# here -- brace expansion happens before parameter expansion, so `{a,b}` inside a
# variable is never expanded and the pattern matches nothing. Space-separated
# patterns do work, because word splitting and pathname expansion both happen
# after the variable is substituted.
# `read -a` splits on whitespace WITHOUT pathname expansion. Iterating an
# unquoted ${RUN_GLOB} instead is a trap: with nullglob already enabled the
# pattern glob-expands against the CWD, matches nothing there, and is removed
# from the word list entirely -- so RUN_DIRS comes out empty for every value of
# RUN_GLOB, including the default, and the job aborts claiming no run dirs exist.
read -r -a _pats <<< "${RUN_GLOB}"
shopt -s nullglob
RUN_DIRS=()
for _pat in "${_pats[@]}"; do
    _matched=("${RUNS}"/${_pat})
    # A pattern matching nothing is a typo or a wrong assumption about a run-dir
    # name, and nullglob drops it without a word -- the job then sweeps a SUBSET
    # and reports success. That is exactly how a two-task grid quietly became a
    # one-task grid: 'gate_hopper_hop_s*' matched nothing and the log said
    # "1 scored, 0 skipped, 0 failed". Fail loudly instead.
    if [[ ${#_matched[@]} -eq 0 ]]; then
        shopt -u nullglob
        echo "FATAL: pattern '${_pat}' matched no run dir under ${RUNS}." >&2
        echo "       Check the name: ls -d ${RUNS}/${_pat}" >&2
        exit 1
    fi
    RUN_DIRS+=("${_matched[@]}")
done
shopt -u nullglob
unset _pat _pats _matched

if [[ ${#RUN_DIRS[@]} -eq 0 ]]; then
    echo "FATAL: no ${RUN_GLOB} run dirs under ${RUNS}. Nothing to score." >&2
    exit 1
fi
echo "found ${#RUN_DIRS[@]} run dirs matching ${RUN_GLOB}"
echo

DONE=0
SKIPPED=0
FAILED=0

for RUN_DIR in "${RUN_DIRS[@]}"; do
    NAME="$(basename "${RUN_DIR}")"

    if [[ -f "${RUN_DIR}/${OUT_NAME}" ]]; then
        echo "[skip] ${NAME} -- ${OUT_NAME} already present"
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    # Timestamped so per-dir cost is readable straight off the log. A single
    # 5-fold fit measured >30min on real latents against a 15-40s estimate from
    # synthetic features, so the log IS the timing measurement from here on.
    echo "[run ] ${NAME} start $(date +%H:%M:%S)"
    # No `|| echo` and no `|| true`: masking a crash as success is how a chained
    # job becomes a silent infinite crash loop. A failure is counted, reported,
    # and reflected in the exit status, but does not abandon the other run dirs
    # -- each is an independent result.
    if python -u scripts/stability.py "${RUN_DIR}" \
        --fold-seeds "${FOLD_SEEDS}" \
        --tree-seeds "${TREE_SEEDS}" \
        --lead-time "${LEAD_TIME}" \
        --out "${RUN_DIR}/${OUT_NAME}"; then
        DONE=$((DONE + 1))
    else
        STATUS=$?
        echo "[FAIL] ${NAME} exited ${STATUS}" >&2
        FAILED=$((FAILED + 1))
    fi
    echo
done

echo "=== done: ${DONE} scored, ${SKIPPED} skipped, ${FAILED} failed | $(date) ==="
[[ ${FAILED} -eq 0 ]]
