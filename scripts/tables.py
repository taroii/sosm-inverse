#!/usr/bin/env python3
import math

import numpy as np
from scipy import stats

import records as R

SEEDS = R.SEEDS
ALPHA = 1e-4
SIGMA = 1e-3
NOISE = R.NOISE
MESHES = R.MESHES
OPERATING = R.OPERATING
PAIRED = R.PAIRED
RATE_CONFIGS = R.RATE_CONFIGS
SENSOR_COUNTS = (9, 16, 36, 64, 100)
SWEEP_POINTS = (0.48, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0)
CRITERION_MESHES = (8, 16, 32)
FIELD_NAMES = ("mu_1", "mu_2", "p")

REFERENCE = {
    2: {"meshes": (8, 16, 32, 64, 128), "ndofs0": 13287, "errors": {
        "v": "2.0e-05 6.5e-07 2.7e-08 1.4e-09 8.2e-11",
        "grad_v": "2.0e-03 1.3e-04 1.1e-05 1.2e-06 1.5e-07",
        "p": "4.6e-04 3.0e-05 2.5e-06 2.6e-07 3.1e-08",
        "E_J": "5.3e-04 3.5e-05 3.0e-06 3.3e-07 3.9e-08",
        "E_mu": "1.0e-04 8.3e-06 9.2e-07 1.1e-07 1.4e-08",
        "E_MA": "2.1e-04 1.6e-05 1.5e-06 1.7e-07 2.0e-08",
        "E_x": "9.4e-06 5.7e-07 3.6e-08 2.2e-09 1.4e-10"}, "rates": {
        "v": "5.0 4.6 4.3 4.1", "grad_v": "4.0 3.5 3.2 3.1",
        "p": "3.9 3.6 3.3 3.1", "E_J": "3.9 3.5 3.2 3.1",
        "E_mu": "3.6 3.2 3.0 3.0", "E_MA": "3.8 3.4 3.2 3.0",
        "E_x": "4.0 4.0 4.0 4.0"}},
    3: {"meshes": (2, 4, 8), "ndofs0": 8380, "errors": {
        "v": "5.9e-03 1.4e-04 3.7e-06", "grad_v": "8.4e-02 6.1e-03 4.1e-04",
        "p": "2.5e-02 1.7e-03 1.4e-04", "E_J": "6.0e-02 2.5e-03 2.1e-04",
        "E_mu": "7.1e-03 3.3e-04 1.7e-05", "E_MA": "1.4e-02 1.2e-03 7.5e-05",
        "E_x": "1.3e-03 6.8e-05 3.5e-06"}, "rates": {
        "v": "5.4 5.3", "grad_v": "3.8 3.9", "p": "3.9 3.6", "E_J": "4.6 3.6",
        "E_mu": "4.5 4.3", "E_MA": "3.6 4.0", "E_x": "4.2 4.3"}},
}


def head(title):
    print(f"\n== {title}")


def med(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else float("nan")


def recovered(cell):
    return {s: R.num(r["summary"], "D_recovered") for s, r in cell.items()}


def convergence_section(runs):
    head("Setup: reproduction of the reference convergence table")
    for d, ref in REFERENCE.items():
        run = R.convergence(runs, ref["meshes"], ref["ndofs0"])
        if run is None:
            print(f"d={d}: no run")
            continue
        rows = run["rows"]
        e_hit = e_all = r_hit = r_all = 0
        for name, printed in ref["errors"].items():
            ours = [R.num(r, name) for r in rows]
            for o, p in zip(ours, printed.split()):
                e_all += 1
                e_hit += f"{o:.1e}" == p
            rates = [math.log2(a / b) for a, b in zip(ours[:-1], ours[1:])]
            for o, p in zip(rates, ref["rates"][name].split()):
                r_all += 1
                r_hit += f"{o:.1f}" == p
        mult = max(abs(R.num(r, c)) for r in rows
                   for c in ("c_l_1", "c_l_2", "c_l_p"))
        print(f"d={d}: {run['name']}  errors matching to two figures "
              f"{e_hit}/{e_all}  rates matching {r_hit}/{r_all}  "
              f"max |multiplier| {mult:.2e}")
        print("   dofs by mesh: " + "  ".join(
            f"N={int(R.num(r, 'N_mesh'))}:{int(R.num(r, 'ndofs'))}" for r in rows))


def gradient_section(runs):
    head("Setup: adjoint gradient against centered finite differences")
    checks = R.gradient_checks(runs)
    for name, err in checks:
        print(f"{name}  best relative error {err:.3e}")
    if checks:
        errs = [e for _, e in checks]
        print(f"runs {len(errs)}  min {min(errs):.3e}  max {max(errs):.3e}")


def noise_section(runs):
    head("Table noise: direct optimization against the noise level")
    pooled, medians, levels = [], [], []
    for sigma in NOISE:
        rec = recovered(R.direct(runs, "x_1", 1.0, sigma, 16, 1.2))
        d = np.array(list(rec.values()))
        err = np.abs(d - 1.0)
        medians.append(np.median(err))
        levels.append(err / sigma)
        pooled += list((d - 1.0) / sigma)
        print(f"sigma={sigma:g}  runs {len(d)}  median |D-1| {np.median(err):.3e}"
              f"  median/sigma {np.median(err) / sigma:.2f}"
              f"  below truth {int((d < 1).sum())}/{len(d)}")
    pooled = np.array(pooled)
    slope = np.polyfit(np.log(NOISE), np.log(medians), 1)[0]
    kw = stats.kruskal(*levels)
    below = int((pooled < 0).sum())
    q1, q3 = np.percentile(np.abs(pooled), [25, 75])
    print(f"log-log slope {slope:.3f}  Kruskal-Wallis p {kw.pvalue:.2f}")
    print(f"pooled runs {len(pooled)}  median |D-1|/sigma {np.median(np.abs(pooled)):.2f}"
          f"  IQR {q1:.2f}-{q3:.2f}  below truth {below}/{len(pooled)}"
          f"  sign test p {stats.binomtest(below, len(pooled)).pvalue:.2f}")


def mesh_section(runs):
    head("Table mesh: direct optimization against the inversion mesh")
    ref = R.convergence(runs, REFERENCE[2]["meshes"], REFERENCE[2]["ndofs0"])
    dofs = ({int(R.num(r, "N_mesh")): int(R.num(r, "ndofs")) for r in ref["rows"]}
            if ref else {})
    prev = None
    for N in MESHES:
        cell = R.direct(runs, "x_1", 1.0, SIGMA, N, 1.2)
        rec = recovered(cell)
        line = f"N={N}  dofs {dofs.get(N, 'n/a')}  runs {len(rec)}"
        if prev is not None:
            both = sorted(set(prev) & set(rec))
            line += (f"  pairs {len(both)}  median |change| "
                     f"{np.median([abs(rec[s] - prev[s]) for s in both]):.3e}")
        line += (f"  range over seeds {max(rec.values()) - min(rec.values()):.3e}"
                 f"  median wall s {med([r['wall_s'] for r in cell.values()]):.1f}"
                 f"  median peak GiB {med([r['peak_rss_gb'] for r in cell.values()]):.2f}")
        print(line)
        prev = rec


def start_section(runs):
    head("Starting guess")
    starts = R.direct_starts(runs, "x_1", 1.0, SIGMA, 16)
    cells = {D0: R.direct(runs, "x_1", 1.0, SIGMA, 16, D0) for D0 in starts}
    total = 0
    for D0, cell in cells.items():
        total += len(cell)
        missing = sorted(set(SEEDS) - set(cell))
        print(f"D_init={D0:g}  converged {len(cell)}/{len(SEEDS)}"
              f"  missing seeds {missing}  median D {med(recovered(cell).values()):.6f}"
              f"  median forward solves "
              f"{med([R.num(r['summary'], 'n_forward') for r in cell.values()]):g}")
    spread = []
    for s in SEEDS:
        vals = [R.num(c[s]["summary"], "D_recovered") for c in cells.values() if s in c]
        if len(vals) > 1:
            spread.append(max(vals) - min(vals))
    print(f"converged {total}/{len(starts) * len(SEEDS)}"
          f"  largest per-seed spread across starts {max(spread):.2e}")


def operating_section(runs):
    head("Table operating point: direct optimization, Hessian and scatter")
    hessians = []
    for D in OPERATING:
        cell = R.direct(runs, "x_1", D, SIGMA, 16, 1.2 * D)
        d = np.array(list(recovered(cell).values()))
        H = med([R.num(r["summary"], "hess_min") for r in cell.values()])
        err = np.median(np.abs(d - D))
        sd = np.std(np.log(d / D), ddof=1)
        hessians.append(H)
        print(f"D_true={D:g}  runs {len(d)}  median |D-D_true| {err:.3e}"
              f"  /D_true^2 {err / D ** 2:.3e}  median H {H:.3e}"
              f"  H^-1/2 {H ** -0.5:.3e}  sd log D {sd:.3e}  ratio {sd * H ** 0.5:.2f}"
              f"  alpha/H {ALPHA / H:.1e}")
    H1 = []
    for D0 in R.direct_starts(runs, "x_1", 1.0, SIGMA, 16):
        for r in R.direct(runs, "x_1", 1.0, SIGMA, 16, D0).values():
            h = R.num(r["summary"], "hess_min")
            if h is not None:
                H1.append(h)
    print(f"H at D_true=1: runs {len(H1)}  spread/median "
          f"{(max(H1) - min(H1)) / np.median(H1):.3f}")
    print(f"H ratio first/last {hessians[0] / hessians[-1]:.1f}  log-log slope "
          f"{np.polyfit(np.log(OPERATING), np.log(hessians), 1)[0]:.2f}")


def criterion_section(crit):
    head("Table criterion: three-solve criterion")
    if not crit:
        print("no criterion log")
        return

    def line(label):
        c = crit.get(label)
        if c is None:
            return f"{label}: not run"
        if c["lambda"] is None:
            return f"{label}: no value"
        a = c["g"] / c["j"]
        lam = c["lambda"]
        tan = a * math.sqrt(1 - c["cos"] ** 2) / (1 - lam)
        corr = (1 - lam) / math.sqrt(1 + 2 * a * c["cos"] + a * a)
        return (f"{label}: lambda_0 {lam:+.4e}  rho {abs(lam):.4e}"
                f"  ||J_D|| {c['j']:.4e}  cos {c['cos']:+.3f}  a {a:.4f}"
                f"  with alpha {abs(c['lambda_reg']):.4e}"
                f"  predicted spread ratio {tan:.3f}  predicted corr {corr:.3f}")

    for N in CRITERION_MESHES:
        print(line(f"mesh N={N}"))
    rho = [abs(crit[f"mesh N={N}"]["lambda"]) for N in CRITERION_MESHES
           if crit.get(f"mesh N={N}")]
    for a, b in zip(rho[:-1], rho[1:]):
        print(f"   change under refinement {abs(b - a) / a * 100:.3f}%")
    js = [crit[f"mesh N={N}"]["j"] for N in CRITERION_MESHES if crit.get(f"mesh N={N}")]
    if js:
        print(f"   ||J_D|| relative spread across meshes {(max(js) - min(js)) / min(js):.1e}")
    for m in SENSOR_COUNTS:
        print(line(f"sensors={m}"))
    for f in FIELD_NAMES:
        print(line(f"field={f}"))
        c = crit.get(f"field={f}")
        if c and c["lambda"] is not None:
            jj = c["j"] ** 2 / SIGMA ** 2
            print(f"   <j,j>_W {jj:.4e}  alpha/<j,j>_W {ALPHA / jj:.3e}"
                  f"  measured reduction {abs(c['lambda']) / abs(c['lambda_reg']):.6e}")
    for D in SWEEP_POINTS:
        print(line(f"D_true={D}"))
    solved = [c for c in crit.values() if c["lambda"] is not None]
    print(f"cells with a value {len(solved)}/{len(crit)}  without: "
          f"{sorted(k for k, c in crit.items() if c['lambda'] is None)}")
    print(f"largest rho {max(abs(c['lambda']) for c in solved):.4e}"
          f"  largest frozen-model discrepancy "
          f"{max(c['consistency'] for c in solved if c['consistency'] is not None):.2e}")
    ref = crit.get("sensors=16")
    if ref and ref["dofs"]:
        print(f"linearized/nonlinear dofs {ref['lin_dofs'] / ref['dofs']:.3f}")


def rate_label(D, sensors):
    return f"sensors={sensors ** 2}" if sensors != 4 else f"D_true={D}"


def rate_section(runs, crit):
    head("Table rate: criterion against the observed rate")
    misfits = []
    for D, sensors in RATE_CONFIGS:
        cell = R.picard(runs, D, sensors)
        if not cell:
            print(f"D_true={D:g} sensors={sensors ** 2}: no runs")
            continue
        rates = np.array([R.num(r["summary"], "outer_rate") for r in cell.values()],
                         dtype=float)
        reasons = [r["summary"].get("stop_reason") for r in cell.values()]
        stalled = [float(R.num(R.rounds(r)[-1], "d_kappa") or 0.0)
                   for r in cell.values()
                   if r["summary"].get("stop_reason") != "converged"]
        last = [[R.num(x, "misfit_rms") for x in R.rounds(r)
                 if R.num(x, "misfit_rms")][-1] / SIGMA for r in cell.values()]
        misfits += last
        c = crit.get(rate_label(D, sensors), {})
        rho = abs(c["lambda"]) if c.get("lambda") is not None else float("nan")
        print(f"D_true={D:g} sensors={sensors ** 2}  runs {len(cell)}  rho {rho:.4f}"
              f"  median rate {np.nanmedian(rates):.4f}"
              f"  range {np.nanmin(rates):.4f}-{np.nanmax(rates):.4f}"
              f"  rho/median {rho / np.nanmedian(rates):.3f}"
              f"  median rounds {med([R.num(r['summary'], 'rounds') for r in cell.values()]):g}"
              f"  converged {reasons.count('converged')}/{len(reasons)}")
        print(f"   sorted rates {' '.join(f'{x:.4f}' for x in np.sort(rates))}")
        print(f"   ratios per estimate "
              f"{sorted(int(R.num(r['summary'], 'outer_rate_n_ratios')) for r in cell.values())}"
              f"  last update of stalled runs {' '.join(f'{x:.1e}' for x in stalled)}"
              f"  misfit/sigma {min(last):.2f}-{max(last):.2f} median {np.median(last):.3f}")
    if misfits:
        print(f"misfit/sigma over all runs {min(misfits):.2f}-{max(misfits):.2f}")


def paired_section(runs):
    head("Tables head-to-head and frozen: Picard against direct, paired by seed")
    for D in PAIRED:
        dc = R.direct(runs, "mu_2", D, SIGMA, 16, 1.2 * D)
        pc = R.picard(runs, D, 4)
        seeds = sorted(set(dc) & set(pc))
        if not seeds:
            print(f"D_true={D:g}: no paired runs")
            continue
        a = np.array([R.num(dc[s]["summary"], "D_recovered") for s in seeds])
        b = np.array([R.num(pc[s]["summary"], "D_recovered") for s in seeds])
        e_dir, e_pic = np.median(np.abs(a - D)), np.median(np.abs(b - D))
        diff = np.median(np.abs(b - a))
        misfit = med([[R.num(x, "misfit_rms") for x in R.rounds(pc[s])
                       if R.num(x, "misfit_rms")][-1] for s in seeds])
        print(f"D_true={D:g}  pairs {len(seeds)}  direct {e_dir:.3e}  Picard {e_pic:.3e}"
              f"  ratio {e_pic / e_dir:.2f}  Picard misfit {misfit:.3e}")
        print(f"   corr {np.corrcoef(a, b)[0, 1]:+.3f}  median |Picard-direct| {diff:.3e}"
              f"  /direct error {diff / e_dir:.2f}  Picard above direct "
              f"{int((b > a).sum())}/{len(seeds)}  sd ratio "
              f"{np.std(b - a, ddof=1) / np.std(a - D, ddof=1):.3f}"
              f"  median H {med([R.num(dc[s]['summary'], 'hess_min') for s in seeds]):.3e}")


def offset_section(runs):
    head("Table per-seed offset: observed against predicted")
    offs = R.offsets(runs)
    pooled = []

    def col(rows, key):
        return np.array([R.num(r, key) for r in rows], dtype=float)

    def regress(label, rows):
        obs, pred = col(rows, "delta_kappa"), col(rows, "pred_delta_kappa")
        fit = stats.linregress(pred, obs)
        print(f"{label}  seeds {len(rows)}  slope {fit.slope:.4f}"
              f"  intercept {fit.intercept:.2e}  R^2 {fit.rvalue ** 2:.6f}"
              f"  sign agreement {int((obs * pred > 0).sum())}/{len(rows)}")

    for D in sorted(offs):
        rows = offs[D]["seeds"]
        pooled += rows
        regress(f"D_true={D:g}", rows)
        orth = np.abs(col(rows, "Jbeta_W_r") / col(rows, "Jfull_W_r"))
        close = np.abs(col(rows, "Jfull_W_r") / col(rows, "H_times_delta") - 1)
        print(f"   median H {np.median(col(rows, 'H_kappa')):.3e}"
              f"  median |<J_beta,r>/<J_full,r>| {np.median(orth):.1e}"
              f"  max |<J_full,r>/(H delta) - 1| {close.max():.1e}"
              f"  max split error {col(rows, 'Jfull_decomp_rel_err').max():.2e}"
              f"  mesh mismatch/sigma {R.num(offs[D]['mismatch'], 'disc_norm_over_sigma'):.3f}")
    if not pooled:
        print("no offset runs")
        return
    regress("pooled", pooled)
    ratio = col(pooled, "pred_delta_kappa") / col(pooled, "delta_kappa")
    err = np.abs(ratio - 1)
    print(f"median predicted/observed {np.median(ratio):.5f}"
          f"  largest relative error {err.max():.3f}"
          f"  runs above 1% {int((err > 0.01).sum())}"
          f"  identity median relative error {np.median(col(pooled, 'grad_vs_g_W_r_rel')):.2e}")
    n = len(list(SEEDS))
    lo, hi = np.sqrt(stats.f.ppf([0.025, 0.975], n - 1, n - 1))
    print(f"95% range of a measured spread ratio, {n} seeds: {lo:.2f}-{hi:.2f} of the true ratio")


def cost_section(runs):
    head("Table cost: direct and Picard at D_true = 1")
    dc = R.direct(runs, "mu_2", 1.0, SIGMA, 16, 1.2)
    print(f"direct  runs {len(dc)}"
          f"  forward {med([R.num(r['summary'], 'n_forward') for r in dc.values()]):g}"
          f"  adjoint {med([R.num(r['summary'], 'n_adjoint') for r in dc.values()]):g}"
          f"  wall s {med([r['wall_s'] for r in dc.values()]):.1f}")
    pc = R.picard(runs, 1.0, 4)
    for label, cell in (("Picard, all runs", pc.values()),
                        ("Picard, converged runs",
                         [r for r in pc.values()
                          if r["summary"].get("stop_reason") == "converged"])):
        cell = list(cell)

        def m(key):
            return med([R.num(r["summary"], key) for r in cell])

        print(f"{label}  runs {len(cell)}  rounds {m('rounds'):g}"
              f"  nonlinear {m('n_nonlinear'):g}  linearized forward {m('n_linearized'):g}"
              f"  linearized adjoint {m('n_lin_adjoint'):g}"
              f"  wall s {med([r['wall_s'] for r in cell]):.1f}")


def main():
    runs = R.load()
    crit = R.criterion()
    print(f"runs read: {len(runs)}")
    convergence_section(runs)
    gradient_section(runs)
    noise_section(runs)
    mesh_section(runs)
    start_section(runs)
    operating_section(runs)
    criterion_section(crit)
    rate_section(runs, crit)
    paired_section(runs)
    offset_section(runs)
    cost_section(runs)


if __name__ == "__main__":
    main()
