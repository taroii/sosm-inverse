import argparse

import numpy as np

from firedrake.petsc import PETSc

from inverse import (FIELDS, LINEARIZED_OK, SCALAR_FIELDS, sensor_points,
                     synthetic_data, Inversion)
from runlog import Run


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--D-true", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-k", type=int, default=None)
    ap.add_argument("--data-N", type=int, default=None)
    ap.add_argument("--sensors", type=int, default=4,
                    help="sensors per spatial direction")
    ap.add_argument("--field", default="x_1", choices=SCALAR_FIELDS,
                    help="observed field; picard.py is restricted to "
                         + ", ".join(LINEARIZED_OK))

    ap.add_argument("--D-init", type=float, default=1.2)
    ap.add_argument("--D-prior", type=float, default=None,
                    help="default: 1.4286 * D_true, the paper's ratio")
    ap.add_argument("--alpha", type=float, default=1e-4)
    ap.add_argument("--d", type=int, default=2, choices=(2, 3))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--N", type=int, default=None)
    ap.add_argument("--method", default="lbfgs", choices=("lbfgs",))
    ap.add_argument("--max-iter", type=int, default=100,
                    help="optimizer iterations")
    ap.add_argument("--gtol", type=float, default=1e-6,
                    help="projected-gradient tolerance; see Inversion.solve")
    ap.add_argument("--D-min", type=float, default=0.5)
    ap.add_argument("--D-max", type=float, default=10.0)
    ap.add_argument("--newton-max-it", type=int, default=50,
                    help="Newton iterations per forward solve")
    ap.add_argument("--cont-max-step", type=float, default=0.35,
                    help="largest continuation step in kappa (0.35 ~ 1.4x in D)")
    ap.add_argument("--tape-continuation", action="store_true",
                    help="put the continuation walk on the tape (old behaviour)")
    ap.add_argument("--verbose", action="store_true",
                    help="show the SNES residual history for each solve")

    ap.add_argument("--check-gradient", action="store_true",
                    help="verify the adjoint gradient instead of inverting")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    if args.N is None:
        args.N = 16 if args.d == 2 else 4
    if args.data_k is None:
        args.data_k = 5 if args.d == 2 else 4
    if args.data_N is None:
        args.data_N = 64 if args.d == 2 else 8

    if args.D_prior is None:
        args.D_prior = (5.0e-2 / 3.5e-2) * args.D_true

    if not (args.D_min <= args.D_init <= args.D_max):
        raise SystemExit(
            f"--D-init {args.D_init} is outside the search bounds "
            f"[{args.D_min}, {args.D_max}].\n"
            f"The continuation walk starts at D=1 and ends at D_init, so an "
            f"out-of-range start is not a hard guess -- it is a guess the "
            f"forward problem may have no solution for. Continuation from "
            f"D=1 has been observed to fail below D ~ 0.45 in this "
            f"configuration. Widen --D-min only if you have measured that the "
            f"forward solve survives there.")

    if args.data_k <= args.k or args.data_N <= args.N:
        PETSc.Sys.Print(
            f"NOTE: data mesh (k={args.data_k}, N={args.data_N}) is not finer "
            f"than the inversion mesh (k={args.k}, N={args.N}); "
            f"discretization errors will partly cancel.", flush=True)

    config = vars(args).copy()
    config.pop("allow_dirty")
    config.pop("verbose")
    slug = "gradient-check" if args.check_gradient else f"invert-{args.method}"

    with Run(slug, config, seed=args.seed, allow_dirty=args.allow_dirty) as run:
        points = sensor_points(args.d, args.sensors)
        data, clean = synthetic_data(points, args.D_true, args.sigma, args.seed,
                                     d=args.d, k=args.data_k, N=args.data_N,
                                     field=FIELDS[args.field])

        PETSc.Sys.Print(f"\nsensors        = {len(points)}", flush=True)
        PETSc.Sys.Print(f"data rms       = {np.sqrt(np.mean(clean**2)):.6e}",
                        flush=True)
        PETSc.Sys.Print(f"noise sigma    = {args.sigma:.6e}", flush=True)

        inv = Inversion(points, data, args.sigma, args.D_init,
                        D_prior=args.D_prior, alpha=args.alpha,
                        d=args.d, k=args.k, N=args.N,
                        field=FIELDS[args.field],
                        newton_max_it=args.newton_max_it,
                        cont_max_step=args.cont_max_step,
                        tape_continuation=args.tape_continuation,
                        quiet=not args.verbose)

        PETSc.Sys.Print(f"continuation   = {inv.n_cont} steps "
                        f"from D=1 to D={args.D_init}", flush=True)

        rms = inv.data_check(args.D_true)
        PETSc.Sys.Print(f"data check     = {rms:.6e} rms at D_true "
                        f"(sigma = {args.sigma:.1e})", flush=True)

        if args.check_gradient:
            _check_gradient(inv, run, args)
            return

        J0 = inv.value()
        g0 = inv.gradient()
        PETSc.Sys.Print(f"J(D_init)      = {J0:.8e}", flush=True)
        PETSc.Sys.Print(f"dJ/dkappa      = {g0:.8e}\n", flush=True)

        D_rec = inv.solve(tol=args.gtol, max_iter=args.max_iter,
                          D_min=args.D_min, D_max=args.D_max)

        HESS_STEPS = (1e-2, 1e-3)
        spectrum = spectrum_coarse = None
        hess_status = "ok"
        try:
            spectrum_coarse, spectrum = inv.hessian_spectrum(steps=HESS_STEPS)
        except Exception as exc:
            hess_status = f"{type(exc).__name__}: {exc}".replace("\n", " ")[:200]
            PETSc.Sys.Print(f"hessian eigs   = UNAVAILABLE", flush=True)
            PETSc.Sys.Print(f"  {hess_status}", flush=True)

        for row in inv.history:
            run.record(**row)

        rel_err = abs(D_rec - args.D_true) / args.D_true
        PETSc.Sys.Print(f"\nsearch bounds  = [{args.D_min}, {args.D_max}]", flush=True)
        PETSc.Sys.Print(f"D_true         = {args.D_true:.8e}", flush=True)
        PETSc.Sys.Print(f"D_recovered    = {D_rec:.8e}", flush=True)
        PETSc.Sys.Print(f"relative error = {rel_err:.6e}", flush=True)
        PETSc.Sys.Print(f"optimizer      = {inv.opt_status}", flush=True)
        PETSc.Sys.Print(f"forward solves = {inv.n_forward}", flush=True)
        PETSc.Sys.Print(f"adjoint solves = {inv.n_adjoint}", flush=True)
        if spectrum is not None:
            for h, eigs in zip(HESS_STEPS, (spectrum_coarse, spectrum)):
                PETSc.Sys.Print(f"hessian eigs   = "
                                f"{', '.join(f'{e:.6e}' for e in eigs)}"
                                f"   (FD step {h:.0e} in kappa)", flush=True)
            PETSc.Sys.Print(f"hessian cost   = {inv.hessian_cost[0]} forward, "
                            f"{inv.hessian_cost[1]} adjoint (excluded above)",
                            flush=True)

        run.record(summary=1, git_sha=run.provenance["git_sha"],
                   D_true=args.D_true, D_recovered=D_rec,
                   rel_err=rel_err, sigma=args.sigma, seed=args.seed,
                   D_init=args.D_init, alpha=args.alpha, k=args.k, N=args.N,
                   D_min=args.D_min, D_max=args.D_max, gtol=args.gtol,
                   d=args.d, method=args.method, field=args.field,
                   n_forward=inv.n_forward, n_adjoint=inv.n_adjoint,
                   opt_status=inv.opt_status,
                   hess_status=hess_status,
                   hess_min=float(spectrum.min()) if spectrum is not None else "",
                   hess_max=float(spectrum.max()) if spectrum is not None else "",
                   hess_min_coarse=(float(spectrum_coarse.min())
                                    if spectrum is not None else ""),
                   hess_step=HESS_STEPS[1], hess_step_coarse=HESS_STEPS[0],
                   hess_n_forward=(inv.hessian_cost[0]
                                   if spectrum is not None else ""))


def _check_gradient(inv, run, args):
    from firedrake.adjoint import taylor_test, pause_annotation, continue_annotation

    g_adj = inv.gradient()
    kappa0 = float(np.log(args.D_init))
    PETSc.Sys.Print(f"\nadjoint dJ/dkappa = {g_adj:.8e}\n", flush=True)

    pause_annotation()
    for eps in np.logspace(-1, -8, 15):
        jp = float(inv.Jhat(inv.at_kappa(kappa0 + eps)))
        jm = float(inv.Jhat(inv.at_kappa(kappa0 - eps)))
        g_fd = (jp - jm) / (2.0 * eps)
        rel = abs(g_fd - g_adj) / max(abs(g_adj), 1e-300)
        run.record(eps=eps, g_fd=g_fd, g_adj=g_adj, rel_err=rel)
        PETSc.Sys.Print(f"  eps={eps:.2e}  fd={g_fd:.8e}  rel_err={rel:.3e}",
                        flush=True)

    rate = taylor_test(inv.Jhat, inv.at(args.D_init), inv.direction(1.0))
    continue_annotation()
    PETSc.Sys.Print(f"\ntaylor_test convergence rate: {rate:.3f}", flush=True)


if __name__ == "__main__":
    main()
