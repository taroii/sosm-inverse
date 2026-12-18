import argparse
import functools
import math

import numpy as np

from firedrake import *
from firedrake.petsc import PETSc

from sosm import SOSMProblem, solve_forward
from inverse import sensor_points, observer

SHARED = {"mm_1": (0, 0), "mm_2": (1, 1), "v": (2, 2),
          "mu_1": (3, 3), "mu_2": (4, 4), "p": (5, 5)}
SCALAR = ("mu_1", "mu_2", "p")

FROZEN = (("x_1", 6, "X_1"), ("x_2", 7, "X_2"),
          ("p", 5, "P"), ("rho_inv", 8, "R"))


class Linearized:
    def __init__(self, problem, gauge_targets):
        self.p = problem
        S = problem.spaces
        self.Z = (S["W_1"] * S["W_2"] * S["V"] * S["U_1"] * S["U_2"] * S["P"]
                  * S["L"] * S["L"] * S["L"])
        self.frozen = {name: Function(S[key], name="bar_" + name)
                       for name, _, key in FROZEN}
        self.gauge = gauge_targets

    def refresh_frozen(self):
        S = self.p.spaces
        self.frozen = {name: Function(S[key], name="bar_" + name)
                       for name, _, key in FROZEN}

    def freeze_at(self, sln):
        for name, idx, _ in FROZEN:
            self.frozen[name].assign(sln.subfunctions[idx])

    def bcs(self, homogeneous=False):
        p = self.p
        g = ([Constant((0.0,) * p.d)] * 3 if homogeneous
             else [p.g_1, p.g_2, p.g_v])
        return [DirichletBC(self.Z.sub(i), g[i], p.bc_markers) for i in range(3)]

    def residual(self, z):
        p = self.p
        dx_, ds_ = p.dx, p.ds
        M_1, M_2, RT = p.M_1, p.M_2, p.RT
        eta, lame, gamma = p.eta, p.lame, p.gamma

        mm_1, mm_2, v, mu_1, mu_2, pr, l_1, l_2, l_p = split(z)
        u_1, u_2, u, w_1, w_2, q, t_1, t_2, t_p = TestFunctions(self.Z)

        xb_1, xb_2, pb, rb = (self.frozen["x_1"], self.frozen["x_2"],
                              self.frozen["p"], self.frozen["rho_inv"])
        _, c_1, c_2 = p.conc_relation(xb_1, xb_2, pb)
        grad_rb = grad(p.rho_inv_ms) if p.use_grad_rho_inv_exact else grad(rb)

        A_visc = 2.0 * eta * inner(sym(grad(v)), sym(grad(u))) * dx_
        A_visc += lame * inner(div(v), div(u)) * dx_

        A_osm = (RT / ((c_1 + c_2) * p.D_12)) * (
            (c_2 / (M_1 * M_1 * c_1)) * inner(mm_1, u_1)
            + (c_1 / (M_2 * M_2 * c_2)) * inner(mm_2, u_2)
            - (1.0 / (M_1 * M_2)) * (inner(mm_1, u_2) + inner(mm_2, u_1))) * dx_
        A_osm += gamma * inner(v - (rb * (mm_1 + mm_2)),
                               u - (rb * (u_1 + u_2))) * dx_

        B = (inner(pr, (rb * div(u_1 + u_2)) + dot(grad_rb, u_1 + u_2))
             - inner(pr, div(u))) * dx_
        B -= ((1.0 / M_1) * inner(mu_1, div(u_1))
              + (1.0 / M_2) * inner(mu_2, div(u_2))) * dx_

        BT = (inner(q, (rb * div(mm_1 + mm_2)) + dot(grad_rb, mm_1 + mm_2))
              - inner(q, div(v))) * dx_
        BT -= ((1.0 / M_1) * inner(w_1, div(mm_1))
               + (1.0 / M_2) * inner(w_2, div(mm_2))) * dx_

        res = A_visc + A_osm + B + BT

        res += (l_1 * w_1 + l_2 * w_2 + l_p * q) * dx_
        res += (mu_1 - self.gauge[0]) * t_1 * dx_
        res += (mu_2 - self.gauge[1]) * t_2 * dx_
        res += (pr - self.gauge[2]) * t_p * dx_

        if p.density_consistency:
            res -= q * inner((rb * (mm_1 + mm_2)) - v, p.nml) * ds_

        res -= (inner(p.f * ((M_1 * c_1) + (M_2 * c_2)), u)
                - inner(w_1, p.r_1_d) - inner(w_2, p.r_2_d)) * dx_

        return res

    def solver_parameters(self, linear=True):
        sp = self.p.solver_parameters()
        sp["pc_fieldsplit_0_fields"] = "0,1,2,3,4,5"
        sp["pc_fieldsplit_1_fields"] = "6,7,8"
        return without_snes(sp) if linear else sp


def without_snes(params):
    out = dict(params)
    for key in [k for k in out if k.startswith("snes_")]:
        out.pop(key)
    return out


def solve_linear_system(a, L, space, bcs, params, fcp):
    out = Function(space)
    solve(a == L, out, bcs=bcs, solver_parameters=params,
          form_compiler_parameters=fcp)
    return out


def point_values(fn, spaces, field):
    P0, P0_input = spaces
    at_points = assemble(interpolate(split(fn)[field], P0))
    return assemble(interpolate(at_points, P0_input)).dat.data_ro.copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=2, choices=(2, 3))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--N", type=int, default=16, help="cells per direction")
    ap.add_argument("--D-true", type=float, default=1.0)
    ap.add_argument("--field", default="mu_2", choices=SCALAR,
                    help="step (A) observable")
    ap.add_argument("--sensors", type=int, default=4,
                    help="sensors per dimension")
    ap.add_argument("--newton-max-it", type=int, default=50,
                    help="Newton iterations per forward solve")
    ap.add_argument("--cont-max-step", type=float, default=0.35,
                    help="largest continuation step in kappa")
    ap.add_argument("--gauge-aware", action="store_true",
                    help="add d(gauge)/dc_bar to C; matches picard.py's map")
    ap.add_argument("--sigma", type=float, default=1e-3,
                    help="noise level; enters only the regularized value")
    ap.add_argument("--alpha", type=float, default=1e-4,
                    help="Tikhonov weight, as in eq. prototype-objective")
    args = ap.parse_args()

    PETSc.Sys.Print(f"\nd={args.d} k={args.k} N={args.N} "
                    f"D_true={args.D_true} field={args.field}")

    problem = SOSMProblem(d=args.d, k=args.k, N_mesh=args.N, quiet=True,
                          newton_max_it=args.newton_max_it)
    fcp = {"quadrature_degree": problem.deg_max}
    n_cont = max(1, math.ceil(abs(math.log(args.D_true)) / args.cont_max_step))
    star = None
    for j in range(1, n_cont + 1):
        D_j = (args.D_true if j == n_cont
               else math.exp(j / n_cont * math.log(args.D_true)))
        star = solve_forward(problem, D_12=D_j, sln=star, check=False)
    PETSc.Sys.Print(f"continuation     {n_cont} step(s) from D=1")
    PETSc.Sys.Print(f"nonlinear dofs   {problem.Z.dim()}")

    vol = problem.vol
    gauge = []
    for i in (3, 4, 5):
        f = Function(problem.R0)
        f.assign(assemble(star.subfunctions[i] * problem.dx) / vol)
        gauge.append(f)

    lin = Linearized(problem, gauge)
    lin.freeze_at(star)
    lin_params = lin.solver_parameters()
    PETSc.Sys.Print(f"linearized dofs  {lin.Z.dim()} "
                    f"({lin.Z.dim() / problem.Z.dim():.3f} of nonlinear)")

    z_lin = Function(lin.Z)
    F_lin = lin.residual(z_lin)
    solve(F_lin == 0, z_lin, bcs=lin.bcs(),
          solver_parameters={**problem.solver_parameters(),
                             "pc_fieldsplit_0_fields": "0,1,2,3,4,5",
                             "pc_fieldsplit_1_fields": "6,7,8"},
          form_compiler_parameters=fcp)

    PETSc.Sys.Print("\nconsistency of the linearization "
                    "(||U_lin - U*|| / ||U*|| per shared field, frozen at c*)")
    for name, (i_nl, i_l) in SHARED.items():
        a_, b_ = z_lin.subfunctions[i_l], star.subfunctions[i_nl]
        num = math.sqrt(assemble(inner(a_ - b_, a_ - b_) * problem.dx))
        den = math.sqrt(assemble(inner(b_, b_) * problem.dx))
        PETSc.Sys.Print(f"  {name:>6s}  {num / den:.6e}")

    dD = Function(problem.R0)
    dD.assign(1.0)

    a_lin = derivative(F_lin, z_lin)
    hom = lin.bcs(homogeneous=True)

    s_D = solve_linear_system(a_lin, -derivative(F_lin, problem.D_12, dD),
                              lin.Z, hom, lin_params, fcp)

    F_nl = problem.residual(star, problem.r_1_d, problem.r_2_d)
    hom_nl = [DirichletBC(problem.Z.sub(i), Constant((0.0,) * problem.d),
                          problem.bc_markers) for i in range(3)]
    sig = solve_linear_system(derivative(F_nl, star),
                              -derivative(F_nl, problem.D_12, dD),
                              problem.Z, hom_nl,
                              without_snes(problem.solver_parameters()), fcp)

    C_sig = functools.reduce(
        lambda a, b: a + b,
        [derivative(F_lin, lin.frozen[name], sig.subfunctions[idx])
         for name, idx, _ in FROZEN])

    gauge_terms = None
    if args.gauge_aware:
        mu_1_cr, mu_2_cr = problem.mu_relation(lin.frozen["x_1"],
                                               lin.frozen["x_2"],
                                               lin.frozen["p"])
        deps = [(mu_1_cr, ("x_1", "p")),
                (mu_2_cr, ("x_2", "p")),
                (lin.frozen["p"], ("p",))]
        idx_of = {name: idx for name, idx, _ in FROZEN}
        for gi, (expr, names) in zip(gauge, deps):
            delta = 0.0
            for nm in names:
                delta += assemble(derivative(expr * problem.dx,
                                             lin.frozen[nm],
                                             sig.subfunctions[idx_of[nm]]))
            d_g = Function(problem.R0)
            d_g.assign(delta / vol)
            PETSc.Sys.Print(f"  d(gauge)/dc_bar . sigma  = {delta / vol:+.6e}")
            term = derivative(F_lin, gi, d_g)
            gauge_terms = term if gauge_terms is None else gauge_terms + term
        C_sig = C_sig + gauge_terms

    s_c = solve_linear_system(a_lin, -C_sig, lin.Z, hom, lin_params, fcp)

    points = sensor_points(args.d, args.sensors)
    spaces = observer(problem.mesh, points)
    i_l = SHARED[args.field][1]

    j = point_values(s_D, spaces, i_l)
    Jc = point_values(s_c, spaces, i_l)

    jj = float(j @ j)
    jJc = float(j @ Jc)
    lam_unreg = -jJc / jj

    r_star = (point_values(z_lin, spaces, i_l)
              - point_values(star, spaces, SHARED[args.field][0]))

    PETSc.Sys.Print(f"\nsensors                 {len(points)} ({args.sensors}^{args.d})")
    PETSc.Sys.Print(f"||r*||_2 at sensors     {np.linalg.norm(r_star):.6e}"
                    "   (dropped second-order terms are O of this)")
    PETSc.Sys.Print(f"||j_D||_2               {np.sqrt(jj):.6e}")
    PETSc.Sys.Print(f"||J_c sigma_nl||_2      {np.linalg.norm(Jc):.6e}")
    PETSc.Sys.Print(f"cos(j_D, J_c sigma_nl)  "
                    f"{jJc / (np.sqrt(jj) * np.linalg.norm(Jc)):+.6f}")

    PETSc.Sys.Print(f"\nC includes the gauge's c_bar dependence: "
                    f"{bool(args.gauge_aware)}  "
                    f"({'picard.py default map' if args.gauge_aware else 'the map derived in the paper'})")
    PETSc.Sys.Print("lambda = -<j,Jc.sigma>_W / (<j,j>_W + R''),  "
                    "rho(DT) = |lambda|, exact for n=2")
    PETSc.Sys.Print(f"  unregularized         lambda = {lam_unreg:+.6e}   "
                    f"rho = {abs(lam_unreg):.6e}")

    D = args.D_true
    W = 1.0 / args.sigma ** 2
    CHAINS = (("beta = 1/D  ", -D ** 2), ("D           ", 1.0),
              ("kappa = logD", D))
    for label, dDdt in CHAINS:
        num = W * jJc * dDdt ** 2
        den = W * jj * dDdt ** 2 + args.alpha
        PETSc.Sys.Print(f"  R in {label}      lambda = {-num / den:+.6e}   "
                        f"rho = {abs(num / den):.6e}")

    PETSc.Sys.Print("\nalpha giving rho(DT) = 1  (negative: already below 1 at alpha = 0)")
    for label, dDdt in CHAINS:
        a_crit = W * (abs(jJc) - jj) * dDdt ** 2
        PETSc.Sys.Print(f"  R in {label}      {a_crit:+.6e}")


if __name__ == "__main__":
    main()
