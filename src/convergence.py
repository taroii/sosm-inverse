import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from firedrake.petsc import PETSc
from sosm import SOSMProblem, solve_forward
from runlog import Run

RATE_FIELDS = ["E_J", "E_mu", "E_x", "E_MA", "p", "grad_v", "v",
               "mm_1", "mm_2", "mu_1", "mu_2", "x_1", "x_2"]
PLOT_FIELDS = ["E_J", "E_mu", "E_x", "E_MA", "p", "grad_v", "v"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=2, choices=(2, 3))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--mesh-type", default="tet", choices=("tet", "hex"))
    ap.add_argument("--N0", type=int, default=8, help="initial cells per direction")
    ap.add_argument("--loops", type=int, default=4, help="number of refinements")
    ap.add_argument("--exact-grad-rho-inv", action="store_true",
                    help="use the exact grad(Psi); paper predicts this restores rate k")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    config = vars(args).copy()
    config.pop("allow_dirty")

    with Run("convergence", config, allow_dirty=args.allow_dirty) as run:
        history = []

        for i in range(args.loops):
            N = args.N0 * (2 ** i)
            PETSc.Sys.Print(f"\n=== refinement {i}, N_mesh = {N} ===", flush=True)

            problem = SOSMProblem(d=args.d, k=args.k,
                                  mesh_type=args.mesh_type, N_mesh=N,
                                  use_grad_rho_inv_exact=args.exact_grad_rho_inv)
            sln = solve_forward(problem)

            errs = problem.errors(sln)
            ndofs = problem.Z.dim()

            row = {"refinement": i, "N_mesh": N, "h": 1.0 / N, "ndofs": ndofs}
            row.update({k: float(v) for k, v in errs.items()})
            row.update({f"c_{k}": v for k, v in problem.constraint_errors.items()})
            run.record(**row)
            history.append(row)

            PETSc.Sys.Print(f"    ndofs = {ndofs}", flush=True)
            for name in PLOT_FIELDS:
                PETSc.Sys.Print(f"    {name:>10s} err = {row[name]:.6e}", flush=True)
            for name, val in problem.constraint_errors.items():
                PETSc.Sys.Print(f"    {name:>10s}     = {val:+.6e}", flush=True)

        PETSc.Sys.Print("\n=== observed rates ===", flush=True)
        h = np.array([r["h"] for r in history])
        if len(history) >= 2:
            for name in RATE_FIELDS:
                e = np.array([r[name] for r in history])
                rates = np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])
                pretty = ", ".join(f"{r:.2f}" for r in rates)
                PETSc.Sys.Print(f"  {name:>10s}: {pretty}", flush=True)

        h = np.array([r["h"] for r in history])
        fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
        for name in PLOT_FIELDS:
            e = np.array([r[name] for r in history])
            ax.loglog(h, e, "o-", label=name)

        anchor = history[0][PLOT_FIELDS[0]]
        for power, style in ((args.k, "k--"), (args.k - 1, "k:")):
            ref = h ** power
            ax.loglog(h, ref * (anchor / ref[0]), style, lw=1,
                      label=f"$h^{{{power}}}$")

        ax.set_xlabel("$h$")
        ax.set_ylabel(r"$L^2$ error")
        ax.set_title(f"SOSM manufactured solution, $d={args.d}$, $k={args.k}$")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(True, which="both", alpha=0.3)

        out = run.dir / "convergence.pdf"
        fig.savefig(out)
        PETSc.Sys.Print(f"\nwrote {out}", flush=True)


if __name__ == "__main__":
    main()
