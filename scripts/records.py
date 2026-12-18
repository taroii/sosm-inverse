import csv
import glob
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")
CRITERION_LOG = os.path.join(ROOT, "criterion-sweep.log")


def num(row, key):
    try:
        x = float(row.get(key))
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def same(a, b):
    return a is not None and abs(a - b) <= 1e-9 * max(1.0, abs(b))


def _read(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _index():
    out = {}
    path = os.path.join(RUNS, "index.csv")
    if os.path.exists(path):
        for row in _read(path):
            out[row["run"]] = row
    for path in glob.glob(os.path.join(RUNS, "*", "summary.json")):
        with open(path) as fh:
            row = json.load(fh)
        out[row["run"]] = row
    return out


def _config(name):
    path = os.path.join(RUNS, name, "config.json")
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        return json.load(fh)


def load():
    index = _index()
    out = []
    for path in sorted(glob.glob(os.path.join(RUNS, "*", "metrics.csv"))):
        rows = _read(path)
        if not rows:
            continue
        name = os.path.basename(os.path.dirname(path))
        slug = name.split("_", 1)[1].rsplit("_", 1)[0]
        summary = next((r for r in reversed(rows)
                        if r.get("summary") not in (None, "", "0")), None)
        meta = index.get(name, {})
        out.append({"name": name, "slug": slug, "rows": rows,
                    "summary": summary, "config": _config(name),
                    "wall_s": num(meta, "wall_s"),
                    "peak_rss_gb": num(meta, "peak_rss_gb")})
    return out


def direct(runs, field, D_true, sigma, N, D_init, k=4, D_min=0.5):
    out = {}
    for run in runs:
        s = run["summary"]
        if s is None or s.get("method") != "lbfgs":
            continue
        if (s.get("field") or "x_1") != field:
            continue
        if (s.get("opt_status") or "ok") != "ok":
            continue
        if not (same(num(s, "D_true"), D_true) and same(num(s, "sigma"), sigma)
                and same(num(s, "N"), N) and same(num(s, "k"), k)
                and same(num(s, "D_init"), D_init)):
            continue
        if num(s, "D_min") is not None and not same(num(s, "D_min"), D_min):
            continue
        if num(s, "D_recovered") is None:
            continue
        out[int(s["seed"])] = run
    return out


def direct_starts(runs, field, D_true, sigma, N):
    starts = set()
    for run in runs:
        s = run["summary"]
        if (s is not None and s.get("method") == "lbfgs"
                and (s.get("field") or "x_1") == field
                and same(num(s, "D_true"), D_true)
                and same(num(s, "sigma"), sigma) and same(num(s, "N"), N)
                and num(s, "D_init") is not None):
            starts.add(round(num(s, "D_init"), 9))
    return sorted(starts)


def picard(runs, D_true, sensors, field="mu_2", sigma=1e-3, N=16, k=4):
    out = {}
    for run in runs:
        s = run["summary"]
        if s is None or s.get("method") != "picard":
            continue
        if (s.get("field") or "") != field:
            continue
        if not (same(num(s, "D_true"), D_true) and same(num(s, "sigma"), sigma)
                and same(num(s, "N"), N) and same(num(s, "k"), k)
                and same(num(s, "sensors"), sensors)):
            continue
        out[int(s["seed"])] = run
    return out


def rounds(run):
    return [r for r in run["rows"] if r.get("round") not in (None, "")]


def offsets(runs):
    out = {}
    for run in runs:
        if run["slug"] != "offset":
            continue
        rows = [r for r in run["rows"] if r.get("test") == "T1-T4"]
        head = [r for r in run["rows"] if r.get("test") == "T5"]
        if rows:
            out[num(rows[0], "D_true")] = {"seeds": rows,
                                           "mismatch": head[0] if head else {}}
    return out


def gradient_checks(runs):
    out = []
    for run in runs:
        if run["slug"] != "gradient-check":
            continue
        errs = [num(r, "rel_err") for r in run["rows"]]
        errs = [e for e in errs if e is not None]
        if errs:
            out.append((run["name"], min(errs)))
    return out


def convergence(runs, meshes, ndofs0):
    pick = None
    for run in runs:
        if run["slug"] != "convergence":
            continue
        if run["config"].get("exact_grad_rho_inv"):
            continue
        rows = run["rows"]
        if [int(num(r, "N_mesh")) for r in rows] != list(meshes):
            continue
        if int(num(rows[0], "ndofs")) != ndofs0 or num(rows[0], "E_J") is None:
            continue
        pick = run
    return pick


def criterion():
    if not os.path.exists(CRITERION_LOG):
        return {}
    with open(CRITERION_LOG) as fh:
        parts = re.split(r"^=== \S+\s+(.+)$", fh.read(), flags=re.M)[1:]

    def grab(pattern, body):
        m = re.search(pattern, body, flags=re.M)
        return float(m.group(1)) if m else None

    out = {}
    for label, body in zip(parts[0::2], parts[1::2]):
        consistency = [float(x) for x in re.findall(
            r"^\s+(?:mm_1|mm_2|v|mu_1|mu_2|p)\s+(\d\S*)\s*$", body, flags=re.M)]
        out[label.strip()] = {
            "lambda": grab(r"unregularized\s+lambda = (\S+)", body),
            "lambda_reg": grab(r"R in kappa = logD\s+lambda = (\S+)", body),
            "j": grab(r"\|\|j_D\|\|_2\s+(\S+)", body),
            "g": grab(r"\|\|J_c sigma_nl\|\|_2\s+(\S+)", body),
            "cos": grab(r"cos\(j_D, J_c sigma_nl\)\s+(\S+)", body),
            "dofs": grab(r"nonlinear dofs\s+(\d+)", body),
            "lin_dofs": grab(r"linearized dofs\s+(\d+)", body),
            "consistency": max(consistency) if consistency else None,
        }
    return out


SEEDS = tuple(range(10))
NOISE = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
MESHES = (8, 16, 32, 64)
STARTS = (0.6, 0.8, 1.2, 1.5, 2.5, 4.0, 8.0)
OPERATING = (0.6, 1.0, 2.0, 4.0)
PAIRED = (0.6, 1.0, 2.0)
RATE_CONFIGS = ((2.0, 4), (1.0, 8), (1.0, 4), (0.6, 4))
CONVERGENCE = {2: ((8, 16, 32, 64, 128), 13287), 3: ((2, 4, 8), 8380)}
CRITERION_LABELS = (
    [f"mesh N={N}" for N in (8, 16, 32)]
    + [f"sensors={m}" for m in (9, 16, 36, 64, 100)]
    + [f"field={f}" for f in ("mu_1", "mu_2", "p")]
    + [f"D_true={D}" for D in (0.48, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0)])


def picard_sha(runs):
    shas = [(r["summary"].get("git_sha") or "")[:7] for r in runs
            if r["summary"] is not None and r["summary"].get("method") == "picard"]
    return shas[-1] if shas else ""


def status(runs):
    crit = criterion()
    n = len(SEEDS)
    paired_picard = sum(len(picard(runs, D, s)) for D, s in RATE_CONFIGS)
    paired_direct = sum(len(direct(runs, "mu_2", D, 1e-3, 16, 1.2 * D)) for D in PAIRED)
    return [
        ("convergence", sum(convergence(runs, *c) is not None
                            for c in CONVERGENCE.values()), len(CONVERGENCE)),
        ("noise", sum(len(direct(runs, "x_1", 1.0, s, 16, 1.2)) for s in NOISE),
         n * len(NOISE)),
        ("mesh", sum(len(direct(runs, "x_1", 1.0, 1e-3, N, 1.2)) for N in MESHES),
         n * len(MESHES)),
        ("start", sum(len(direct(runs, "x_1", 1.0, 1e-3, 16, D0)) for D0 in STARTS),
         n * len(STARTS)),
        ("operating", sum(len(direct(runs, "x_1", D, 1e-3, 16, 1.2 * D))
                          for D in OPERATING), n * len(OPERATING)),
        ("criterion", sum(1 for k in CRITERION_LABELS
                          if crit.get(k, {}).get("lambda") is not None),
         len(CRITERION_LABELS)),
        ("paired", paired_picard + paired_direct,
         n * (len(RATE_CONFIGS) + len(PAIRED))),
        ("offset", sum(len(c["seeds"]) for c in offsets(runs).values()),
         n * len(PAIRED)),
    ]


def main():
    runs = load()
    if sys.argv[1:] == ["picard-sha"]:
        print(picard_sha(runs))
        return
    for stage, have, want in status(runs):
        print(f"{stage} {have} {want}")


if __name__ == "__main__":
    main()
