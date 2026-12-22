"""
Block E2 summary: how much the server learns from the updates it inverts. Plan: results/inversion_leakage/PLAN.md.

Reads results/inversion_leakage/raw/<ds>/a<alpha>_seed<seed>.csv (scripts/inversion_leakage.py) and writes
results/inversion_leakage/analysis/summary.csv and summary.txt. Descriptive only: per dataset, alpha, checkpoint
and measure, the client-level values are first averaged within each run (10 clients), then the mean and a CI95
with t over the 5 seeds are reported. Stops if any of the 30 runs is missing.

Usage: venv/bin/python scripts/analyze_inversion_leakage.py
"""

import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

E2 = "results/inversion_leakage"
SEEDS = [120, 121, 122, 123, 124]
ALPHAS = [0.5, 0.1, 0.05]
DATASETS = ["mnist", "bloodmnist"]
CHECKPOINTS = [1, 10, 50, 150]


def ci95(v):
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    n = len(v)
    if n < 2:
        return (v.mean() if n else np.nan), np.nan, np.nan, n
    m, se = v.mean(), v.std(ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.975, n - 1)
    return m, m - t * se, m + t * se, n


def main():
    fs = sorted(glob.glob(f"{E2}/raw/*/a*_seed*.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    runs = d.groupby(["dataset", "alpha", "seed"]).size()
    assert len(runs) == len(DATASETS) * len(ALPHAS) * len(SEEDS), f"{len(runs)} runs found, 30 expected"
    assert set(d["round"]) == set(CHECKPOINTS), sorted(set(d["round"]))
    if "absent_exact" in d:
        d["absent_exact"] = d["absent_exact"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
    cols = {"sr_recon": ["own", "other", "gap", "s_r"], "prototype": ["own", "other", "gap", "n_classes_used"],
            "labels": ["own", "absent_classes", "absent_exact"]}
    rows = []
    for meas, cs in cols.items():
        x = d[d.measure == meas]
        per_run = x.groupby(["dataset", "alpha", "seed", "round"])[cs].mean().reset_index()
        for (ds, a, r), g in per_run.groupby(["dataset", "alpha", "round"]):
            for c in cs:
                m, lo, hi, n = ci95(g[c])
                name = "spearman_rho" if (meas == "labels" and c == "own") else c
                rows.append({"dataset": ds, "alpha": a, "round": r, "measure": meas, "value": name,
                             "mean": m, "lo": lo, "hi": hi, "n_seeds": n,
                             "clients_with_value": int(x[(x.dataset == ds) & (x.alpha == a) & (x["round"] == r)]
                                                       .shape[0])})
    res = pd.DataFrame(rows)
    os.makedirs(f"{E2}/analysis", exist_ok=True)
    res.to_csv(f"{E2}/analysis/summary.csv", index=False)
    key = res[res.value.isin(["gap", "spearman_rho", "absent_exact"])]
    wide = key.assign(cell=key["mean"].map("{:+.3f}".format) + " [" + key["lo"].map("{:+.3f}".format) + "; "
                      + key["hi"].map("{:+.3f}".format) + "]")
    wide = wide.pivot_table(index=["dataset", "alpha", "round"], columns=["measure", "value"], values="cell",
                            aggfunc="first")
    pd.set_option("display.width", 250)
    text = wide.to_string()
    print(text)
    with open(f"{E2}/analysis/summary.txt", "w") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
