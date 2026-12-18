#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo "interpreter       $(command -v python)"
python - <<'PY'
import importlib
import sys

print(f"python            {sys.version.split()[0]}")
for name in ("firedrake", "petsc4py", "numpy", "scipy", "matplotlib"):
    try:
        module = importlib.import_module(name)
        print(f"{name:17s} {getattr(module, '__version__', 'unknown')}")
    except Exception as exc:
        print(f"{name:17s} not importable ({type(exc).__name__})")
PY
echo "OMP_NUM_THREADS   ${OMP_NUM_THREADS:-unset}"
echo "stack limit       $(ulimit -s)"
echo "git commit        $(git rev-parse --short HEAD)"
echo "uncommitted files $(git status --porcelain | wc -l | tr -d ' ')"

echo
echo "forward solve, d=2 k=2 N=4"
PYTHONPATH="src:${PYTHONPATH:-}" python - <<'PY'
from sosm import SOSMProblem, solve_forward

problem = SOSMProblem(d=2, k=2, N_mesh=4, quiet=True)
sln = solve_forward(problem)
errs = problem.errors(sln)
print(f"dofs              {problem.Z.dim()}")
for name in ("v", "p", "E_J", "E_mu", "E_x"):
    print(f"error {name:11s} {float(errs[name]):.6e}")
PY

echo
echo "converged runs present (have/expected)"
python scripts/records.py | awk '{ printf "  %-12s %s/%s\n", $1, $2, $3 }'
