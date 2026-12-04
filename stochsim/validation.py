"""Validation tests V1-V3 (usable from the app, from pytest, or the command line)."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .parser import parse_model
from .gillespie import gillespie
from .ensemble import run_ensemble, make_grid, to_grid
from .antimony import to_antimony

V1_MODEL = """\
-> A; k1
A -> ; k2
A = 0
k1 = 10
k2 = 0.1
"""

V2_MODEL = """\
J1: A + B -> C; k1
J2: C -> A + B; k2
J3: 2 A -> D; k3
J4: -> A; k4
J5: D -> ; k5
$X -> A; k6
A = 100
B = 50
C = 0
D = 0
X = 10
k1 = 0.001
k2 = 0.1
k3 = 0.0005
k4 = 2
k5 = 0.05
k6 = 0.2
"""

SAVED_TELLURIUM = os.path.join(os.path.dirname(__file__), "..", "data", "tellurium_v2.json")


def run_v1(n_runs=1000, t_end=100.0, seed=1):
    """Poisson steady state: variance/mean of final A should be ~1."""
    m = parse_model(V1_MODEL)
    seeds = np.random.SeedSequence(seed).spawn(n_runs)
    finals = np.empty(n_runs)
    for i, ss in enumerate(seeds):
        t, x = gillespie(m, t_end, np.random.default_rng(ss))
        finals[i] = x[-1, 0]
    mean, var = finals.mean(), finals.var(ddof=1)
    ratio = var / mean
    # Expected sampling error of var/mean for Poisson with n runs is ~ sqrt(2/(n-1)).
    tol = max(0.10, 3 * np.sqrt(2.0 / (n_runs - 1)))
    passed = abs(ratio - 1) < tol and abs(mean - 100) < 3 * np.sqrt(100 / n_runs) + 1
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(finals, bins=np.arange(finals.min() - 0.5, finals.max() + 1.5, 1),
            density=True, alpha=0.7, label="simulation")
    from math import lgamma, log, exp
    xs = np.arange(int(finals.min()), int(finals.max()) + 1)
    pois = [exp(-100 + k * log(100) - lgamma(k + 1)) for k in xs]
    ax.plot(xs, pois, "r-", label="Poisson(100)")
    ax.set_xlabel("final A")
    ax.set_ylabel("density")
    ax.set_title(f"V1: mean={mean:.1f}, var/mean={ratio:.3f}")
    ax.legend()
    fig.tight_layout()
    return {"passed": bool(passed), "mean": mean, "var": var, "ratio": ratio,
            "tolerance": tol, "fig": fig,
            "message": f"mean = {mean:.2f}, variance = {var:.2f}, variance/mean = {ratio:.3f} "
                       f"(expected 1 +/- {tol:.2f})"}


def run_v3(seed=42):
    """Same seed -> identical output; different seeds -> different output."""
    m = parse_model(V2_MODEL)
    t1, x1 = gillespie(m, 20.0, np.random.default_rng(seed))
    t2, x2 = gillespie(m, 20.0, np.random.default_rng(seed))
    t3, x3 = gillespie(m, 20.0, np.random.default_rng(seed + 1))
    same = len(t1) == len(t2) and np.array_equal(t1, t2) and np.array_equal(x1, x2)
    diff = not (len(t1) == len(t3) and np.array_equal(t1, t3))
    e1 = run_ensemble(m, 20.0, 1.0, 20, seed=seed)
    e2 = run_ensemble(m, 20.0, 1.0, 20, seed=seed)
    ens_same = np.array_equal(e1["mean"], e2["mean"]) and np.array_equal(e1["sd"], e2["sd"])
    passed = same and diff and ens_same
    return {"passed": bool(passed), "same_seed_identical": same,
            "different_seed_differs": diff, "ensemble_same_seed_identical": ens_same,
            "message": f"same seed identical: {same}; different seed differs: {diff}; "
                       f"ensemble repeatable: {ens_same}"}


def tellurium_ensemble(model, t_end, dt, n_runs):
    """Run the exported Antimony in Tellurium. Returns (grid, mean, sd) or raises."""
    import tellurium as te
    r = te.loada(to_antimony(model))
    grid = make_grid(t_end, dt)
    species = model.species
    data = np.empty((n_runs, len(grid), len(species)))
    for i in range(n_runs):
        r.reset()
        r.setSeed(1000 + i)
        res = r.gillespie(0, t_end, points=None, selections=["time"] + species)
        times, vals = res[:, 0], res[:, 1:]
        data[i] = to_grid(times, vals, grid)
    return grid, data.mean(axis=0), data.std(axis=0, ddof=1)


def run_v2(n_runs=500, t_end=50.0, dt=1.0, seed=7, use_saved=None):
    """Compare our ensemble with Tellurium's (live if installed, else saved results)."""
    m = parse_model(V2_MODEL)
    ours = run_ensemble(m, t_end, dt, n_runs, seed=seed)
    source = "live Tellurium"
    tel = None
    if use_saved is not True:
        try:
            g, mean, sd = tellurium_ensemble(m, t_end, dt, n_runs)
            tel = {"grid": g, "mean": mean, "sd": sd, "n": n_runs}
        except Exception:
            tel = None
    if tel is None:
        if not os.path.exists(SAVED_TELLURIUM):
            return {"passed": None, "fig": None,
                    "message": "Tellurium is not installed and no saved results were found."}
        d = json.load(open(SAVED_TELLURIUM))
        tel = {"grid": np.array(d["grid"]), "mean": np.array(d["mean"]),
               "sd": np.array(d["sd"]), "n": d["n"]}
        source = "saved Tellurium results"

    n1, n2 = ours["n"], tel["n"]
    # skip t = 0 (both deterministic there: sd = 0)
    sl = slice(1, None)
    se = np.sqrt(ours["sd"][sl] ** 2 / n1 + tel["sd"][sl] ** 2 / n2)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (ours["mean"][sl] - tel["mean"][sl]) / se, 0.0)
    # SD agreement: SD of an SD ~ sd / sqrt(2(n-1))
    sse = np.sqrt(ours["sd"][sl] ** 2 / (2 * (n1 - 1)) + tel["sd"][sl] ** 2 / (2 * (n2 - 1)))
    with np.errstate(divide="ignore", invalid="ignore"):
        zs = np.where(sse > 0, (ours["sd"][sl] - tel["sd"][sl]) / sse, 0.0)
    # Test statistic: fraction of points within 3 SE (allow a few stray points,
    # since many correlated grid points are tested at once).
    frac_mean = float(np.mean(np.abs(z) < 3))
    frac_sd = float(np.mean(np.abs(zs) < 3))
    passed = frac_mean > 0.95 and frac_sd > 0.95

    ns = len(m.species)
    fig, axes = plt.subplots(2, ns, figsize=(3 * ns, 5), sharex=True, squeeze=False)
    for i, s in enumerate(m.species):
        axes[0, i].plot(ours["grid"], ours["mean"][:, i], label="ours")
        axes[0, i].plot(tel["grid"], tel["mean"][:, i], "--", label="Tellurium")
        axes[0, i].set_title(f"{s} mean")
        axes[1, i].plot(ours["grid"], ours["sd"][:, i], label="ours")
        axes[1, i].plot(tel["grid"], tel["sd"][:, i], "--", label="Tellurium")
        axes[1, i].set_title(f"{s} SD")
        axes[1, i].set_xlabel("time")
    axes[0, 0].legend()
    fig.tight_layout()
    return {"passed": bool(passed), "fig": fig, "source": source,
            "frac_mean_within_3se": frac_mean, "frac_sd_within_3se": frac_sd,
            "max_abs_z_mean": float(np.max(np.abs(z))),
            "message": f"[{source}] {frac_mean:.1%} of mean points and {frac_sd:.1%} of SD points "
                       f"within 3 standard errors"}


if __name__ == "__main__":
    for name, fn in [("V1", run_v1), ("V2", run_v2), ("V3", run_v3)]:
        r = fn()
        print(name, "PASS" if r["passed"] else "FAIL", "-", r["message"])
