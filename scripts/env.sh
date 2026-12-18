#!/usr/bin/env bash
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_ROOT

VENV="${FIREDRAKE_VENV:-$REPO_ROOT/venv-firedrake}"

if [[ -f "$VENV/bin/activate" ]]; then
    if [[ -n "${CONDA_PREFIX:-}" ]]; then
        echo "WARNING: conda env '${CONDA_DEFAULT_ENV:-?}' is active under the venv." >&2
        echo "         Run 'conda deactivate' before building or running solves." >&2
    fi
    [[ "${VIRTUAL_ENV:-}" == "$VENV" ]] || source "$VENV/bin/activate"
    ACTIVE="venv:$(basename "$VENV")"
elif [[ -n "${CONDA_ENV:-}" ]]; then
    if [[ "${CONDA_DEFAULT_ENV:-}" != "$CONDA_ENV" ]]; then
        source "$(conda info --base)/etc/profile.d/conda.sh"
        conda activate "$CONDA_ENV"
    fi
    ACTIVE="conda:$CONDA_ENV"
else
    echo "ERROR: no Firedrake environment found." >&2
    echo "  expected a venv at $VENV" >&2
    echo "  set FIREDRAKE_VENV=/path/to/venv, or CONDA_ENV=name for a conda install" >&2
    return 1 2>/dev/null || exit 1
fi

[[ -f "$REPO_ROOT/.firedrake-env" ]] && set -a && source "$REPO_ROOT/.firedrake-env" && set +a

ulimit -s unlimited

export MPLBACKEND=Agg

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"

echo "env: $ACTIVE  repo=$REPO_ROOT  stack=$(ulimit -s)  petsc=${PETSC_ARCH:-unset}"
