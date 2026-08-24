#!/bin/bash
# Bring stale run dirs up to date with the current detector set, on CPU.
#
# Why this exists: `results/` mirrors for every `_s1`/`_s2` run carry seven
# detectors and no `supervised_lead` -- they were rescored before the learned
# detectors existed, and only the `_s0` files were re-mirrored afterwards. So
# `compare.py`'s seed aggregate reports `n_seeds=1` for the project's headline
# detector while three runs sit on disk. That is a silently wrong output from
# existing tooling, not a missing feature.
#
# Not a job array: array elements count individually against the four-queued-job
# quota (scripts/submit_hpc.sh:19). One job, sequential, resumable.
#
#   sbatch scripts/rescore_job.sh
#
# Env overrides:
#   RUN_GLOB  which run dirs to consider  (default gate_*)
#
# The skip condition is CONTENT, not existence: a stale `rescored.json` is
# already present in these dirs, so skipping on the filename would skip exactly
# the dirs that need the work.

#SBATCH --partition=short
#SBATCH --job-name=wmfd-rescore
# rescore rebuilds conformal + both learned detectors and runs the full sweep.
# The learned fits are the same ~30min-per-dir cost measured for the stability
# sweep, so 8 dirs is a few hours. 12h is generous; short caps at 2 days.
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
# Measured on a real run dir: MaxRSS ~628MB for one traces.npz plus fits.
#SBATCH --mem=8G
#SBATCH --requeue

set -euo pipefail

SCRATCH="/scratch/${USER}"
RUNS="${SCRATCH}/WModel/runs"
RUN_GLOB="${RUN_GLOB:-gate_*}"

echo "=== rescore stale run dirs | job ${SLURM_JOB_ID:-local} | $(date) ==="
echo "  node      : $(hostname)"
echo "  runs root : ${RUNS}"
echo "  run_glob  : ${RUN_GLOB}"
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

# No cuda and no MUJOCO_GL: rescoring reads cached traces and rolls no models.
module load anaconda3/2024.06

_conda_base="$(conda info --base 2>/dev/null || true)"
if [[ -n "${_conda_base}" && -f "${_conda_base}/etc/profile.d/conda.sh" ]]; then
    source "${_conda_base}/etc/profile.d/conda.sh"
    conda activate wmfd
fi
unset _conda_base
export PATH="${HOME}/.conda/envs/wmfd/bin:${PATH}"

# /scratch reaps by atime; existence is not health.
python -c "import encodings" 2>/dev/null || {
    echo "FATAL: conda env 'wmfd' is gutted (scratch purge). Re-run scripts/setup_hpc.sh." >&2
    exit 1
}

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
echo

# ---------- helpers ----------

# Exit 0 when the file already carries supervised_lead, so the dir is current.
has_supervised() {
    [[ -f "$1" ]] || return 1
    python -c "
import json, sys
try:
    rows = json.load(open(sys.argv[1]))['results']
except Exception:
    sys.exit(1)
sys.exit(0 if any(r['detector'] == 'supervised_lead' for r in rows) else 1)
" "$1"
}

# ---------- sweep ----------

# Space-separated patterns, not a brace list: brace expansion runs before
# parameter expansion, so `{a,b}` inside a variable never expands.
# `read -a` splits without pathname expansion. An unquoted ${RUN_GLOB} in the
# `for` list would glob against the CWD under nullglob and vanish, emptying
# RUN_DIRS for every input.
read -r -a _pats <<< "${RUN_GLOB}"
shopt -s nullglob
RUN_DIRS=()
for _pat in "${_pats[@]}"; do
    _matched=("${RUNS}"/${_pat})
    # nullglob drops a non-matching pattern silently, so the job would sweep a
    # subset and still report success. Fail loudly.
    if [[ ${#_matched[@]} -eq 0 ]]; then
        shopt -u nullglob
        echo "FATAL: pattern '${_pat}' matched no run dir under ${RUNS}." >&2
        exit 1
    fi
    RUN_DIRS+=("${_matched[@]}")
done
shopt -u nullglob
unset _pat _pats _matched

if [[ ${#RUN_DIRS[@]} -eq 0 ]]; then
    echo "FATAL: no ${RUN_GLOB} run dirs under ${RUNS}. Nothing to do." >&2
    exit 1
fi
echo "considering ${#RUN_DIRS[@]} run dirs"
echo

DONE=0
SKIPPED=0
FAILED=0

for RUN_DIR in "${RUN_DIRS[@]}"; do
    NAME="$(basename "${RUN_DIR}")"

    if has_supervised "${RUN_DIR}/rescored.json"; then
        echo "[skip] ${NAME} -- rescored.json already has supervised_lead"
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    if [[ ! -f "${RUN_DIR}/traces.npz" ]]; then
        echo "[FAIL] ${NAME} -- no traces.npz; cannot rescore, must be regenerated" >&2
        FAILED=$((FAILED + 1))
        continue
    fi

    echo "[run ] ${NAME} start $(date +%H:%M:%S)"
    # rescore.py exits 0 or 1 on the GATE VERDICT, not on success -- exit 1 means
    # "the gate did not pass", which is a legitimate result and must not be
    # reported as a failure. Only 2+ (missing traces, crash) is a real error.
    # Even so, the exit code is not what is trusted here: success is verified by
    # the OUTCOME, i.e. that supervised_lead is now present in the output.
    set +e
    python -u scripts/rescore.py "${RUN_DIR}" --quiet
    STATUS=$?
    set -e
    if [[ ${STATUS} -gt 1 ]]; then
        echo "[FAIL] ${NAME} rescore exited ${STATUS}" >&2
        FAILED=$((FAILED + 1))
        continue
    fi

    if has_supervised "${RUN_DIR}/rescored.json"; then
        echo "[ok  ] ${NAME} now carries supervised_lead (gate verdict exit ${STATUS})"
        DONE=$((DONE + 1))
    else
        echo "[FAIL] ${NAME} rescore returned ${STATUS} but supervised_lead is absent" >&2
        FAILED=$((FAILED + 1))
    fi
    echo
done

echo "=== done: ${DONE} rescored, ${SKIPPED} already current, ${FAILED} failed | $(date) ==="
[[ ${FAILED} -eq 0 ]]
