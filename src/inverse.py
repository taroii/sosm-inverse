import hashlib
import json

import numpy as np

from firedrake import *
from firedrake.adjoint import *
from firedrake.petsc import PETSc

from sosm import SOSMProblem, solve_forward

__all__ = ["FIELDS", "LINEARIZED_OK", "SCALAR_FIELDS", "X1", "MU2",
           "sensor_points", "observer", "observe", "synthetic_data",
           "Inversion"]

MM1, MM2, V, MU1, MU2, P = 0, 1, 2, 3, 4, 5
X1 = 6
X2 = 7
FIELDS = {"mm_1": MM1, "mm_2": MM2, "v": V,
          "mu_1": MU1, "mu_2": MU2, "p": P, "x_1": X1, "x_2": X2}
LINEARIZED_OK = ("mu_1", "mu_2", "p")
SCALAR_FIELDS = ("mu_1", "mu_2", "p", "x_1", "x_2")


def _scalar(control):
    if isinstance(control, (list, tuple)):
        control = control[0]
    return float(control.dat.data_ro[0])


def sensor_points(d, n_per_dim, margin=0.15):
    axis = np.linspace(margin, 1.0 - margin, n_per_dim)
    grids = np.meshgrid(*([axis] * d), indexing="ij")
    return np.column_stack([g.ravel() for g in grids])


def observer(mesh, points):
    vom = VertexOnlyMesh(mesh, points)
    return (FunctionSpace(vom, "DG", 0),
            FunctionSpace(vom.input_ordering, "DG", 0))


def observe(sln, spaces, field=X1):
    P0, P0_input = spaces
    at_points = assemble(interpolate(split(sln)[field], P0))
    return assemble(interpolate(at_points, P0_input))


def _cache_path(d, k, N, D_true, points, field):
    from runlog import provenance, repo_root
    blob = json.dumps({"d": d, "k": k, "N": N, "D": D_true, "field": field,
                       "pts": np.asarray(points).round(12).tolist(),
                       "sha": provenance()["git_sha"]}, sort_keys=True).encode()
    cache = repo_root() / "runs" / ".data_cache"
    return cache / (hashlib.sha256(blob).hexdigest()[:16] + ".npy")


def hash_sigma(sigma):
    return int(np.float64(sigma).view(np.uint64))


def synthetic_data(points, D_true, sigma, seed, d=2, k=5, N=64, field=X1):
    path = _cache_path(d, k, N, D_true, points, field)
    if path.exists():
        clean = np.load(path)
    else:
        pause_annotation()
        problem = SOSMProblem(d=d, k=k, N_mesh=N, quiet=True)
        sln = solve_forward(problem, D_12=D_true, check=False)
        clean = observe(sln, observer(problem.mesh, points), field).dat.data_ro.copy()
        continue_annotation()
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, clean)

    rng = np.random.default_rng(np.random.SeedSequence([seed, hash_sigma(sigma)]))
    noisy = clean + rng.normal(0.0, sigma, size=clean.shape)
    return noisy, clean


class Inversion:
    def __init__(self, points, data, sigma, D_init, D_prior=None, alpha=1e-4,
                 d=2, k=4, N=16, field=X1, newton_max_it=50, quiet=True,
                 cont_max_step=0.35, sigma_ref=1e-3, tape_continuation=False):
        self.points = points
        self.sigma = sigma
        self.scale = (sigma / sigma_ref) ** 2
        self.field = field
        self.alpha = alpha
        self.n_forward = 0
        self.n_adjoint = 0
        self.history = []

        pause_annotation()
        self.problem = SOSMProblem(d=d, k=k, N_mesh=N, quiet=quiet,
                                   newton_max_it=newton_max_it)

        self.cont_trace = []

        self.kappa = Function(self.problem.R0, name="kappa")
        self.kappa.assign(float(np.log(D_init)))
        self.problem.D_12 = exp(self.kappa)

        self.kappa_prior = Function(self.problem.R0)
        self.kappa_prior.assign(float(np.log(D_prior if D_prior is not None else D_init)))

        self.guess = self.problem.initial_guess()

        self.P0, self.P0_input = observer(self.problem.mesh, points)
        self.data = Function(self.P0_input)
        self.data.dat.data[:] = data
        continue_annotation()

        self.kappa_ref = 0.0
        span = abs(float(np.log(D_init)) - self.kappa_ref)
        self.n_cont = max(1, int(np.ceil(span / cont_max_step)))

        self.tape_continuation = tape_continuation
        self._solves_per_eval = self.n_cont if tape_continuation else 1

        self.Jhat = self._build()
        self.n_forward = self.n_cont


    def _build(self):
        control = Control(self.kappa)

        sln = Function(self.problem.Z)
        sln.assign(self.guess)
        kappa_end = float(self.kappa.dat.data_ro[0])

        if not self.tape_continuation:
            pause_annotation()

        n_walk = self.n_cont if self.tape_continuation else self.n_cont - 1
        for j in range(1, n_walk + 1):
            frac = j / self.n_cont
            kap_j = self.kappa_ref + frac * (kappa_end - self.kappa_ref)
            if self.tape_continuation:
                self.problem.D_12 = exp(self.kappa_ref
                                        + frac * (self.kappa - self.kappa_ref))
            else:
                self.problem.D_12 = Constant(float(np.exp(kap_j)))
            PETSc.Sys.Print(f"  continuation {j}/{self.n_cont}: "
                            f"D = {np.exp(kap_j):.6f}", flush=True)
            sln = solve_forward(self.problem, sln=sln, check=False)
            self.cont_trace.append(float(np.exp(kap_j)))

        if not self.tape_continuation:
            continue_annotation()
            self.problem.D_12 = exp(self.kappa)
            PETSc.Sys.Print(f"  taped solve at D = {np.exp(kappa_end):.6f} "
                            f"(walk of {n_walk} untaped)", flush=True)
            sln = solve_forward(self.problem, sln=sln, check=False)
            self.cont_trace.append(float(np.exp(kappa_end)))

        obs = observe(sln, (self.P0, self.P0_input), self.field)
        misfit = 0.5 * inner(obs - self.data, obs - self.data) / self.sigma ** 2

        dkappa = self.kappa - self.kappa_prior
        reg = 0.5 * self.alpha * inner(dkappa, dkappa)

        J = self.scale * (assemble(misfit * dx)
                          + assemble(reg * dx(self.problem.mesh)))

        return ReducedFunctional(J, control,
                                 eval_cb_post=self._on_eval,
                                 derivative_cb_post=self._on_derivative)

    def _on_eval(self, value, controls):
        self.n_forward += self._solves_per_eval
        kappa = _scalar(controls)
        self.history.append({"eval": self.n_forward,
                             "J": float(value),
                             "kappa": kappa,
                             "D_12": float(np.exp(kappa))})

    def _on_derivative(self, value, derivative, controls):
        self.n_adjoint += self._solves_per_eval
        return derivative


    def data_check(self, D_true):
        pause_annotation()
        saved, self.problem.D_12 = self.problem.D_12, Constant(float(D_true))
        sln = Function(self.problem.Z)
        sln.assign(self.guess)
        sln = solve_forward(self.problem, sln=sln, check=False)
        obs = observe(sln, (self.P0, self.P0_input), self.field)
        diff = obs.dat.data_ro - self.data.dat.data_ro
        self.problem.D_12 = saved
        continue_annotation()
        return float(np.sqrt(np.mean(diff ** 2)))

    def at_kappa(self, kappa):
        f = Function(self.problem.R0)
        f.assign(float(kappa))
        return f

    def at(self, D):
        return self.at_kappa(np.log(D))

    def direction(self, value=1.0):
        return self.at_kappa(value)

    def value(self, D=None):
        return float(self.Jhat(self.at(D))) if D else float(self.Jhat.functional)

    def gradient(self):
        return float(self.Jhat.derivative().dat.data_ro[0])

    def solve(self, tol=1e-6, max_iter=100, D_min=0.5, D_max=10.0):
        self.opt_status = "ok"
        try:
            opt = minimize(self.Jhat, method="L-BFGS-B",
                           bounds=[float(np.log(D_min)), float(np.log(D_max))],
                           options={"gtol": tol, "maxiter": max_iter})
            kappa_opt = float(opt.dat.data_ro[0])
        except Exception as exc:
            if not self.history:
                raise
            self.opt_status = f"{type(exc).__name__}: {exc}".replace("\n", " ")[:160]
            best = min(self.history, key=lambda r: r["J"])
            kappa_opt = float(best["kappa"])
            PETSc.Sys.Print(
                f"\noptimizer exited abnormally; falling back to the best of "
                f"{len(self.history)} iterates: D = {np.exp(kappa_opt):.8e}",
                flush=True)
            PETSc.Sys.Print(f"  {self.opt_status}", flush=True)

        self.Jhat(self.at_kappa(kappa_opt))
        self.kappa_opt = np.array([kappa_opt])
        return float(np.exp(kappa_opt))

    def hessian_spectrum(self, steps=(1e-2, 1e-3)):
        kappa = np.asarray(self.kappa_opt, dtype=float)
        m = kappa.size
        saved = (self.n_forward, self.n_adjoint, len(self.history))

        def grad_at(k):
            f = Function(self.problem.R0)
            f.dat.data[:] = k
            self.Jhat(f)
            return np.array(self.Jhat.derivative().dat.data_ro, dtype=float)

        spectra = []
        for h in steps:
            H = np.zeros((m, m))
            for j in range(m):
                e = np.zeros(m)
                e[j] = h
                H[:, j] = (grad_at(kappa + e) - grad_at(kappa - e)) / (2.0 * h)
            spectra.append(np.linalg.eigvalsh(0.5 * (H + H.T)))

        grad_at(kappa)

        self.hessian_cost = (self.n_forward - saved[0], self.n_adjoint - saved[1])
        self.n_forward, self.n_adjoint = saved[0], saved[1]
        del self.history[saved[2]:]
        return spectra
