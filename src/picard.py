import argparse
import time

import numpy as np

from firedrake import *
from firedrake.adjoint import *
from firedrake.exceptions import ConvergenceError
from firedrake.petsc import PETSc
from pyadjoint import Tape, set_working_tape

from sosm import SOSMProblem, solve_forward
from inverse import (FIELDS, LINEARIZED_OK, sensor_points, observer, observe,
                     synthetic_data)
from diag_picard import Linearized, FROZEN
from runlog import Run


class PicardInversion:
    def __init__(self, points, data, sigma, D_init, D_true, D_prior=None,
                 alpha=1e-4, d=2, k=4, N=16, field="mu_2", newton_max_it=50,
                 quiet=True, sigma_ref=1e-3, cont_max_step=0.35,
                 fixed_gauge=False):
        if field not in LINEARIZED_OK:
            raise SystemExit(
                f"--field {field} is not a variable of the Picard-linearized "
                f"system, so step (A) would have zero parameter sensitivity and "
                f"would return the prior every round without raising. Choose "
                f"from {LINEARIZED_OK}. See E14 in notes/results.md.")
        self.field = field
        self.field_idx = FIELDS[field]
        self.sigma = sigma
        self.alpha = alpha
        self.D_true = D_true
        self.cont_max_step = cont_max_step
        self.fixed_gauge = fixed_gauge
        self._gauge_held = None
        self.scale = (sigma / sigma_ref) ** 2

        pause_annotation()
        self.problem = SOSMProblem(d=d, k=k, N_mesh=N, quiet=quiet,
                                   newton_max_it=newton_max_it)
        self.kappa = Function(self.problem.R0, name="kappa")
        self.kappa.assign(float(np.log(D_init)))
        self.kappa_prior = Function(self.problem.R0)
        self.kappa_prior.assign(float(np.log(
            D_prior if D_prior is not None else D_init)))

        self.P0, self.P0_input = observer(self.problem.mesh, points)
        self.data = Function(self.P0_input)
        self.data.dat.data[:] = data

        self.gauge = [Function(self.problem.R0) for _ in range(3)]
        self.lin = Linearized(self.problem, self.gauge)

        span = abs(float(np.log(D_init)))
        self.n_cont = max(1, int(np.ceil(span / cont_max_step)))
        self.state = self.problem.initial_guess()
        self.kappa_at_state = 0.0
        self.n_nonlinear = 0
        self._step_B(float(np.log(D_init)), n_steps=self.n_cont)
        continue_annotation()

        self.n_linearized = 0
        self.n_lin_adjoint = 0
        self.history = []


    def _step_B(self, kappa, n_steps=1):
        start = self.kappa_at_state
        backup = self.state.copy(deepcopy=True)
        pause_annotation()
        saved = self.problem.D_12
        try:
            for j in range(1, n_steps + 1):
                kap_j = start + (j / n_steps) * (kappa - start)
                self.problem.D_12 = Constant(float(np.exp(kap_j)))
                self.state = solve_forward(self.problem, sln=self.state,
                                           check=False)
                self.n_nonlinear += 1
        except ConvergenceError:
            self.problem.D_12 = saved
            continue_annotation()
            finer = max(2, int(np.ceil(abs(kappa - start) / self.cont_max_step)))
            if n_steps >= finer:
                raise
            PETSc.Sys.Print(
                f"  step (B) Newton failed; retrying as {finer} continuation "
                f"steps from D = {np.exp(start):.6f}", flush=True)
            self.state = backup
            self.kappa_at_state = start
            return self._step_B(kappa, n_steps=finer)
        self.problem.D_12 = saved
        continue_annotation()
        self.kappa_at_state = kappa

    def _refresh_frozen_data(self):
        assert self.lin.gauge is self.gauge, (
            "Linearized must share the gauge list, not a copy of it")
        self.lin.refresh_frozen()
        self.gauge[:] = [Function(self.problem.R0) for _ in range(3)]

    def _update_gauge(self):
        if self.fixed_gauge and self._gauge_held is not None:
            for target, val in zip(self.gauge, self._gauge_held):
                target.assign(val)
            return
        xb_1, xb_2, pb = (self.lin.frozen["x_1"], self.lin.frozen["x_2"],
                          self.lin.frozen["p"])
        mu_1_cr, mu_2_cr = self.problem.mu_relation(xb_1, xb_2, pb)
        vol, dx_ = self.problem.vol, self.problem.dx
        for target, expr in zip(self.gauge, (mu_1_cr, mu_2_cr, pb)):
            target.assign(assemble(expr * dx_) / vol)
        if self.fixed_gauge:
            self._gauge_held = [float(g.dat.data_ro[0]) for g in self.gauge]

    def _frozen_data_values(self):
        def live(f):
            try:
                return float(f.dat.data_ro[0])
            except Exception:
                return float("nan")

        def taped(f):
            try:
                cp = f.block_variable.checkpoint
                return float(cp.dat.data_ro[0]) if cp is not None else float("nan")
            except Exception:
                return float("nan")

        x1 = self.lin.frozen["x_1"]
        return {"gauge_mu_2_live": live(self.gauge[1]),
                "gauge_mu_2_taped": taped(self.gauge[1]),
                "x_1_bar_live": live(x1),
                "x_1_bar_taped": taped(x1)}

    def _inner_functional(self):
        set_working_tape(Tape())
        control = Control(self.kappa)
        self.problem.D_12 = exp(self.kappa)

        z = Function(self.lin.Z)
        F = self.lin.residual(z)
        prob = NonlinearVariationalProblem(
            F, z, bcs=self.lin.bcs(),
            form_compiler_parameters={"quadrature_degree":
                                      self.problem.deg_max})
        NonlinearVariationalSolver(
            prob,
            solver_parameters=self.lin.solver_parameters(linear=False)).solve()
        self.n_linearized += 1

        obs = observe(z, (self.P0, self.P0_input), self.field_idx)
        misfit = 0.5 * inner(obs - self.data, obs - self.data) / self.sigma ** 2
        dk = self.kappa - self.kappa_prior
        reg = 0.5 * self.alpha * inner(dk, dk)
        J = self.scale * (assemble(misfit * dx)
                          + assemble(reg * dx(self.problem.mesh)))

        self.inner_history = []

        def on_eval(value, controls):
            self.n_linearized += 1
            c = controls[0] if isinstance(controls, (list, tuple)) else controls
            self.inner_history.append((float(c.dat.data_ro[0]), float(value)))

        def on_derivative(value, derivative, controls):
            self.n_lin_adjoint += 1
            return derivative

        return ReducedFunctional(J, control, eval_cb_post=on_eval,
                                 derivative_cb_post=on_derivative)

    def _nonlinear_misfit(self):
        pause_annotation()
        obs = observe(self.state, (self.P0, self.P0_input), self.field_idx)
        r = obs.dat.data_ro - self.data.dat.data_ro
        continue_annotation()
        return float(np.sqrt(np.mean(r ** 2)))

    def _concentrations(self):
        return np.concatenate([self.state.subfunctions[i].dat.data_ro.copy()
                               for _, i, _ in FROZEN])


    def run(self, rounds=12, gtol=1e-6, max_inner=100,
            D_min=0.5, D_max=10.0, tol=1e-8, stall_max=2):
        kappa_prev = float(self.kappa.dat.data_ro[0])
        c_prev = self._concentrations()
        stalls = 0
        self.stop_reason = f"round limit {rounds} reached"

        for k in range(1, rounds + 1):
            t0 = time.time()
            pause_annotation()
            self._refresh_frozen_data()
            self.lin.freeze_at(self.state)
            self._update_gauge()
            continue_annotation()

            Jhat = self._inner_functional()
            frozen_now = self._frozen_data_values()
            opt_status = "ok"
            try:
                opt = minimize(Jhat, method="L-BFGS-B",
                               bounds=[float(np.log(D_min)),
                                       float(np.log(D_max))],
                               options={"gtol": gtol, "maxiter": max_inner})
                kappa_new = float(opt.dat.data_ro[0])
            except Exception as exc:
                opt_status = f"{type(exc).__name__}: {exc}".replace("\n", " ")[:160]
                kappa_new = (min(self.inner_history, key=lambda t: t[1])[0]
                             if self.inner_history else kappa_prev)
                PETSc.Sys.Print(f"  inner solve failed: {opt_status}",
                                flush=True)
            self.kappa.assign(kappa_new)

            self._step_B(kappa_new)
            c_new = self._concentrations()

            d_kappa = abs(kappa_new - kappa_prev)
            d_c = float(np.sqrt(np.mean((c_new - c_prev) ** 2)))
            row = {"round": k,
                   "D": float(np.exp(kappa_new)),
                   "kappa": kappa_new,
                   "d_kappa": d_kappa,
                   "d_c": d_c,
                   "err_vs_true": abs(float(np.exp(kappa_new)) - self.D_true)
                                  / self.D_true,
                   "misfit_rms": self._nonlinear_misfit(),
                   "n_nonlinear": self.n_nonlinear,
                   "n_linearized": self.n_linearized,
                   "n_lin_adjoint": self.n_lin_adjoint,
                   "wall_s": time.time() - t0,
                   "opt_status": opt_status,
                   **frozen_now}
            self.history.append(row)
            PETSc.Sys.Print(
                f"  round {k:>2d}  D = {row['D']:.8e}  |dkappa| = {d_kappa:.3e}"
                f"  |dc| = {d_c:.3e}  misfit = {row['misfit_rms']:.4e}"
                f"  nl/lin = {self.n_nonlinear}/{self.n_linearized}", flush=True)
            PETSc.Sys.Print(
                f"           gauge_mu_2 live/taped = "
                f"{frozen_now['gauge_mu_2_live']:+.12e} / "
                f"{frozen_now['gauge_mu_2_taped']:+.12e}"
                f"   x_1_bar[0] live/taped = "
                f"{frozen_now['x_1_bar_live']:+.12e} / "
                f"{frozen_now['x_1_bar_taped']:+.12e}", flush=True)

            kappa_prev, c_prev = kappa_new, c_new

            stalls = 0 if opt_status == "ok" else stalls + 1
            if opt_status == "ok" and d_kappa < tol and d_c < tol:
                self.stop_reason = "converged"
                break
            if stalls >= stall_max:
                self.stop_reason = f"stalled: {stalls} consecutive inner failures"
                PETSc.Sys.Print(f"  {self.stop_reason}", flush=True)
                break

        return float(np.exp(kappa_prev))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=2, choices=(2, 3))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--N", type=int, default=16)
    ap.add_argument("--data-k", type=int, default=None)
    ap.add_argument("--data-N", type=int, default=None)
    ap.add_argument("--sensors", type=int, default=4)
    ap.add_argument("--field", default="mu_2", choices=LINEARIZED_OK)
    ap.add_argument("--D-true", type=float, default=1.0)
    ap.add_argument("--D-init", type=float, default=1.2)
    ap.add_argument("--D-prior", type=float, default=None,
                    help="default: 1.4286 * D_true, the paper's ratio")
    ap.add_argument("--sigma", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=1e-4)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--gtol", type=float, default=1e-6)
    ap.add_argument("--max-inner", type=int, default=100)
    ap.add_argument("--tol", type=float, default=1e-8)
    ap.add_argument("--D-min", type=float, default=0.5)
    ap.add_argument("--D-max", type=float, default=10.0)
    ap.add_argument("--newton-max-it", type=int, default=50)
    ap.add_argument("--fixed-gauge", action="store_true",
                    help="compute the gauge once, never update it")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    if args.data_k is None:
        args.data_k = 5 if args.d == 2 else 4
    if args.data_N is None:
        args.data_N = 64 if args.d == 2 else 8
    if args.D_prior is None:
        args.D_prior = (5.0e-2 / 3.5e-2) * args.D_true

    config = vars(args).copy()
    config.pop("allow_dirty")
    config.pop("verbose")

    with Run("picard", config, seed=args.seed,
             allow_dirty=args.allow_dirty) as run:
        points = sensor_points(args.d, args.sensors)
        data, clean = synthetic_data(points, args.D_true, args.sigma, args.seed,
                                     d=args.d, k=args.data_k, N=args.data_N,
                                     field=FIELDS[args.field])
        PETSc.Sys.Print(f"\nfield          = {args.field}", flush=True)
        PETSc.Sys.Print(f"sensors        = {len(points)}", flush=True)
        PETSc.Sys.Print(f"data rms       = {np.sqrt(np.mean(clean**2)):.6e}",
                        flush=True)
        PETSc.Sys.Print(f"noise sigma    = {args.sigma:.6e}\n", flush=True)

        inv = PicardInversion(points, data, args.sigma, args.D_init,
                              args.D_true, D_prior=args.D_prior,
                              alpha=args.alpha, d=args.d, k=args.k, N=args.N,
                              field=args.field,
                              newton_max_it=args.newton_max_it,
                              fixed_gauge=args.fixed_gauge,
                              quiet=not args.verbose)

        t0 = time.time()
        D_rec = inv.run(rounds=args.rounds, gtol=args.gtol,
                        max_inner=args.max_inner, D_min=args.D_min,
                        D_max=args.D_max, tol=args.tol)
        wall = time.time() - t0

        for row in inv.history:
            run.record(**row)

        rel_err = abs(D_rec - args.D_true) / args.D_true
        dk = [r["d_kappa"] for r in inv.history
              if r["round"] > 1 and r["opt_status"] == "ok"]
        trans = []
        for v in dk:
            if v <= 0 or (trans and v >= trans[-1]):
                break
            trans.append(v)
        ratios = [trans[i + 1] / trans[i] for i in range(len(trans) - 1)]
        rate, n_fit = "", len(ratios)
        if n_fit >= 2:
            rate = float(np.median(ratios))

        PETSc.Sys.Print(f"\nrounds            = {len(inv.history)}", flush=True)
        PETSc.Sys.Print(f"stop reason       = {inv.stop_reason}", flush=True)
        PETSc.Sys.Print(f"D_true            = {args.D_true:.8e}", flush=True)
        PETSc.Sys.Print(f"D_recovered       = {D_rec:.8e}", flush=True)
        PETSc.Sys.Print(f"relative error    = {rel_err:.6e}", flush=True)
        PETSc.Sys.Print(f"outer rate        = {rate}   (median of {n_fit} "
                        f"consecutive ratios of |dkappa| over the decaying "
                        f"stretch of clean rounds, first round dropped, of "
                        f"{len(inv.history)} rounds; compare rho(DT) from "
                        f"diag_picard.py)", flush=True)
        PETSc.Sys.Print(f"nonlinear solves  = {inv.n_nonlinear}", flush=True)
        PETSc.Sys.Print(f"linearized solves = {inv.n_linearized} forward, "
                        f"{inv.n_lin_adjoint} adjoint", flush=True)
        PETSc.Sys.Print(f"wall s            = {wall:.2f}", flush=True)

        run.record(summary=1, git_sha=run.provenance["git_sha"],
                   method="picard", field=args.field,
                   D_true=args.D_true, D_recovered=D_rec, rel_err=rel_err,
                   sigma=args.sigma, seed=args.seed, D_init=args.D_init,
                   D_prior=args.D_prior, alpha=args.alpha,
                   k=args.k, N=args.N, d=args.d,
                   rounds=len(inv.history), outer_rate=rate,
                   outer_rate_n_ratios=n_fit, sensors=args.sensors,
                   stop_reason=inv.stop_reason,
                   fixed_gauge=int(args.fixed_gauge),
                   n_nonlinear=inv.n_nonlinear,
                   n_linearized=inv.n_linearized,
                   n_lin_adjoint=inv.n_lin_adjoint, wall_s=wall,
                   opt_status=";".join(sorted({r["opt_status"]
                                              for r in inv.history})))


if __name__ == "__main__":
    main()
