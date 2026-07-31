#!/usr/bin/env bash
# Activate the wmfd environment on a login node.
#
#   source scripts/env.sh
#
# SOURCE it, do not execute it. `bash scripts/env.sh` activates the env inside a
# child shell that exits immediately, leaving your shell exactly as it was.
#
# Deliberately no `set -euo pipefail`: this runs in your interactive shell, and
# a non-zero return from any line would close the terminal.

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    echo "ERROR: source this script, don't execute it:  source scripts/env.sh" >&2
    exit 1
fi

module load anaconda3/2024.06
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate wmfd

# `module load anaconda` prepends base conda, which can shadow the env EVEN
# AFTER conda activate. Learned on DiffMamba; make the interpreter explicit
# rather than hoped-for.
export PATH="${HOME}/.conda/envs/wmfd/bin:${PATH}"

# /scratch reaps by atime and gutted a TinyLM conda env between two runs:
# __pycache__ survived, the .py sources vanished, and the interpreter died
# while the env still looked present. Cheap to check, expensive to discover
# halfway through an analysis.
if python -c "import encodings, wmfd" 2>/dev/null; then
    echo "wmfd ready: $(python -c 'import sys; print(sys.executable)')"
else
    echo "WARNING: env is broken or wmfd is not installed." >&2
    echo "  rebuild:  bash scripts/setup_hpc.sh" >&2
fi
