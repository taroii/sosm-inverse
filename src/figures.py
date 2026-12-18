#!/usr/bin/env python3
import argparse, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import records as R

ROOT = R.ROOT
TOL = 1e-8

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, GREY = "#0b0b0b", "#8a8984"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f2f7fd", "#7fb0e8", "#174f93"])

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 10,
    "axes.titlesize": 10, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "pdf.fonttype": 42,
})


def picard_runs():
    runs = R.load()
    out = {}
    for D, sensors in ((0.6, 4), (2.0, 4), (1.0, 8), (1.0, 4)):
        cell = R.picard(runs, D, sensors)
        for seed in sorted(cell):
            rounds = R.rounds(cell[seed])
            k = np.array([int(float(r["round"])) for r in rounds])
            d = np.array([R.num(r, "d_kappa") or 0.0 for r in rounds])
            out.setdefault((D, sensors ** 2), []).append(
                (k, d, R.num(cell[seed]["summary"], "outer_rate")))
    return out


def criterion_sweep():
    return {label: c["lambda"] for label, c in R.criterion().items()
            if c["lambda"] is not None}


def fig_setup(outdir):
    s = np.linspace(0, 1, 401)
    X, Y = np.meshgrid(s, s)
    g = np.sin(np.pi * X) * np.sin(np.pi * Y)
    mu1, mu2 = g / 0.5, g / 2.0
    x1 = np.exp(mu1) / (np.exp(mu1) + np.exp(mu2))
    a = np.linspace(0.15, 0.85, 4)
    SX, SY = np.meshgrid(a, a)
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.8), layout="constrained")
    for ax, f, name, ticks, title in zip(axes, (x1, mu2), (r"$x_1$", r"$\mu_2$"),
                            ([0.5, 0.6, 0.7, 0.8], [0, 0.1, 0.2, 0.3, 0.4, 0.5]),
                            (r"Mole fraction $x_1$", r"Chemical potential $\mu_2$")):
        im = ax.imshow(f, origin="lower", extent=(0, 1, 0, 1), cmap=BLUES,
                       interpolation="bilinear")
        pts = ax.plot(SX.ravel(), SY.ravel(), "o", ms=3.5, mfc="white",
                      mec=INK, mew=0.7)
        ax.set_xlabel("$x$", labelpad=-6)
        ax.set_ylabel("$y$", labelpad=-4, rotation=0)
        ax.set_title(title)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        cb = fig.colorbar(im, ax=ax, shrink=0.9)
        cb.outline.set_visible(False)
        cb.set_ticks(ticks)
        cb.set_label(name, rotation=0, labelpad=8, va="center")
        ax.spines[:].set_visible(False)
    fig.legend(pts, ["Sensor"], loc="outside lower center", handletextpad=0.1)
    save(fig, outdir, "fig_setup")


def fig_rate(outdir):
    runs, lam = picard_runs(), criterion_sweep()
    cfg = [((0.6, 16), "D_true=0.6", r"$D_{\rm true}=0.6$"),
           ((2.0, 16), "D_true=2.0", r"$D_{\rm true}=2.0$"),
           ((1.0, 64), "sensors=64", r"$D_{\rm true}=1.0$, 64 sensors"),
           ((1.0, 16), "D_true=1.0", r"$D_{\rm true}=1.0$")]
    fig, ax = plt.subplots(figsize=(4.8, 3.1), layout="constrained")
    for (D, m), lab, name in cfg:
        rs = runs[(D, m)]
        rho = abs(lam[lab])
        end = 0
        for i, (k, d, _) in enumerate(rs):
            keep = d >= TOL
            end = max(end, k[keep].max())
            ax.semilogy(k[keep], d[keep], "-", color=BLUE, lw=1.6, alpha=0.5,
                        label="Observed" if (i, D) == (0, 0.6) else None)
        a = np.median([d[k == 2][0] for k, d, _ in rs])
        ks = np.arange(2, end + 1)
        ax.semilogy(ks, a * rho ** (ks - 2.0), "--", color=INK, lw=1.0,
                    label="Predicted" if D == 0.6 else None)
        print(f"  {name}: runs={len(rs)} rho={rho:.4f} median observed="
              f"{np.median([r for *_, r in rs]):.4f} "
              f"updates below tol, not drawn={sum((d < TOL).sum() for _, d, _ in rs)}"
              f" of {sum(len(d) for _, d, _ in rs)}")
    ax.set_xlabel("Outer round $k$")
    ax.set_ylabel(r"$|\kappa^{(k+1)}-\kappa^{(k)}|$")
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
    ax.legend(loc="upper right")
    ax.set_ylim(1e-10, 1)
    ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1]); ax.minorticks_off()
    for x, y, D, m in [(3.7, 1.0e-8, 1.0, 16), (5.9, 7e-9, 1.0, 64),
                       (8.2, 1.4e-8, 2.0, 16), (12.6, 4.5e-9, 0.6, 16)]:
        t = rf"$D_{{\rm true}}={D}$" + f"\n$n_{{\\rm obs}}={m}$"
        ax.text(x, y, t, ha="center", va="top", fontsize=9)
    save(fig, outdir, "fig_rate")


def fig_criterion(outdir):
    lam = criterion_sweep()
    ms = [9, 16, 36, 64, 100]
    Ds = [0.48, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0]
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.5), sharey=True,
                             layout="constrained")
    for ax, xs, ys, xlab in [
            (axes[0], ms, [lam[f"sensors={m}"] for m in ms], r"Sensors $n_{\rm obs}$"),
            (axes[1], Ds, [lam[f"D_true={D}"] for D in Ds], r"$D_{\rm true}$")]:
        ax.plot(xs, ys, "-", color=BLUE, lw=1.8, label=r"$\lambda_0$")
        ax.axhline(0, color=GREY, lw=0.9, ls="--", zorder=1,
                   label=r"$\lambda_0=0$ (fastest convergence)")
        ax.set_xscale("log"); ax.minorticks_off()
        ax.set_xticks(xs, [f"{x:g}" for x in xs])
        ax.set_xlabel(xlab)
    axes[0].set_ylabel(r"$\lambda_0$")
    axes[1].legend(loc="lower right")
    save(fig, outdir, "fig_criterion")


def fig_offset(outdir):
    pts = {}
    for D, cell in R.offsets(R.load()).items():
        for r in cell["seeds"]:
            h = math.sqrt(float(r["H_kappa"]))
            pts.setdefault(D, []).append(
                (float(r["pred_delta_kappa"]) * h, float(r["delta_kappa"]) * h))
    fig, ax = plt.subplots(figsize=(3.3, 3.1), layout="constrained")
    lim = 1.1 * max(abs(v) for q in pts.values() for xy in q for v in xy)
    ax.plot([-lim, lim], [-lim, lim], "-", color=GREY, lw=0.7, zorder=1)
    for (D, q), c, mk in zip(sorted(pts.items()), (BLUE, ORANGE, AQUA), "os^"):
        x, y = np.array(q).T
        ax.plot(x, y, mk, color=c, ms=5, mec="white", mew=0.5,
                label=rf"$D_{{\rm true}}={D}$")
        print(f"  D={D}: n={len(q)} slope={np.polyfit(x, y, 1)[0]:.4f} "
              f"max |offset|={np.abs(y).max():.3f}")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    t = [-0.5, 0, 0.5]
    ax.set_xticks(t); ax.set_yticks(t)
    ax.set_xlabel("Predicted offset"); ax.set_ylabel("Observed offset")
    ax.legend(loc="upper left", handletextpad=0.2, borderaxespad=0)
    save(fig, outdir, "fig_offset")


def save(fig, outdir, stem):
    fig.savefig(os.path.join(outdir, f"{stem}.pdf"),
                metadata={"CreationDate": None, "Creator": None, "Producer": None})
    plt.close(fig)
    print(f"wrote {stem}.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(ROOT, "figures"))
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    for f in (fig_setup, fig_rate, fig_criterion, fig_offset):
        f(a.outdir)


if __name__ == "__main__":
    main()
