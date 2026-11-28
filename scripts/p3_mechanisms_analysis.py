"""
Signal combination x memory on the F3 grid (results/p3_mechanisms/ADDENDUM.md). 4 inclusion rules x 2 values of
lambda, paired by cell and seed, seeds 62-71, 19 cells, both datasets:
    cos  cos_bin       (lam 2) results/f3_confirmation   cos_bin_lam1  (lam 1) results/f3_cos_lam1
    sr   sr_bin        (lam 2) results/f3_confirmation   sr_bin_lam1   (lam 1) results/p3_mechanisms
    and  tri_all       (lam 2) results/f3_confirmation   tri_all_lam1  (lam 1) results/f3_lam1
    or   tri_any       (lam 2) results/p3_mechanisms     tri_any_lam1  (lam 1) results/p3_mechanisms
`and` excludes a client only when both signals flag it (the TRIAGE rule); `or` excludes it when either does.
Contrasts, per cell and seed, then the mean over the cells per seed (10 pairs): every pair of rules at fixed
lambda, the memory effect of each rule (lam 2 - lam 1) and the difference of memory effects between every pair of
rules. Two-sided Wilcoxon signed-rank and t CI95 over the per-seed values, in percentage points, without multiplicity
correction (exploratory). Per cell: the memory effect of each rule and the rule contrasts beyond 2 standard errors
over seeds, descriptive.
Writes results/p3_mechanisms/analysis/{results.txt,per_seed.csv,per_cell.csv}.

Usage: venv/bin/python -m scripts.p3_mechanisms_analysis
"""

import glob
import itertools
import os

import numpy as np
import pandas as pd
from scipy import stats

ARMS = {
    ("cos", 2): ("results/f3_confirmation", "cos_bin"),
    ("cos", 1): ("results/f3_cos_lam1", "cos_bin_lam1"),
    ("sr", 2): ("results/f3_confirmation", "sr_bin"),
    ("sr", 1): ("results/p3_mechanisms", "sr_bin_lam1"),
    ("and", 2): ("results/f3_confirmation", "tri_all"),
    ("and", 1): ("results/f3_lam1", "tri_all_lam1"),
    ("or", 2): ("results/p3_mechanisms", "tri_any"),
    ("or", 1): ("results/p3_mechanisms", "tri_any_lam1"),
}
RULES = ["cos", "sr", "and", "or"]
OUT = "results/p3_mechanisms/analysis"
KEY = ["alpha", "attack_type", "seed"]
HORIZONS = {"bloodmnist": [250, 150, 300], "mnist": [150]}  # first = primary
SEEDS = list(range(62, 72))


def load(base, system, ds, horizons):
    fs = [f for f in glob.glob(f"{base}/raw/{ds}/{system}/*.csv")]
    d = pd.concat([pd.read_csv(f, usecols=KEY + ["round", "accuracy"]) for f in fs], ignore_index=True)
    d = d[d["round"].isin(horizons)]
    assert sorted(d.seed.unique()) == SEEDS, (base, system, ds)
    n = d.groupby("round").size()
    assert (n == 190).all(), (base, system, ds, n.to_dict())
    return d.set_index(KEY + ["round"])["accuracy"]


def summarize(v):
    lo, hi = stats.t.interval(0.95, len(v) - 1, loc=v.mean(), scale=stats.sem(v))
    p = stats.wilcoxon(v, alternative="two-sided").pvalue if np.any(v != 0) else 1.0
    return v.mean(), lo, hi, int((v > 0).sum()), p


def contrasts(m):
    """Columns of per-cell contrasts, in p.p.: name -> Series."""
    c = {}
    for lam in (2, 1):
        for a, b in itertools.combinations(RULES, 2):
            c[f"{a}-{b} lam{lam}"] = 100 * (m[f"{a}{lam}"] - m[f"{b}{lam}"])
    for r in RULES:
        c[f"memory {r}"] = 100 * (m[f"{r}2"] - m[f"{r}1"])
    for a, b in itertools.combinations(RULES, 2):
        c[f"memory {a} - memory {b}"] = c[f"memory {a}"] - c[f"memory {b}"]
    return pd.DataFrame(c)


def main():
    os.makedirs(OUT, exist_ok=True)
    out = ["# Signal combination x memory on the F3 grid (exploratory)", "",
           "and = exclude only when both signals flag; or = exclude when either flags; memory r = A(r, lam 2) - A(r, lam 1)",
           ""]
    seed_rows, cell_rows = [], []
    for ds, hs in HORIZONS.items():
        m = pd.DataFrame({f"{r}{lam}": load(*v, ds, hs) for (r, lam), v in ARMS.items()}).reset_index()
        assert len(m) == 190 * len(hs) and not m.isna().any().any()
        cs = contrasts(m)
        m = pd.concat([m, cs], axis=1)
        arms = [f"{r}{lam}" for r in RULES for lam in (2, 1)]
        for h in hs:
            g = m[m["round"] == h]
            s = g.groupby("seed")[arms + list(cs.columns)].mean()
            tag = " (primary)" if h == hs[0] else ""
            out += [f"## {ds} H={h}{tag}", "", "Arm means: " + ", ".join(f"{a} {s[a].mean():.4f}" for a in arms), "",
                    "| contrast | mean (p.p.) | CI95 | seeds > 0 | Wilcoxon p |", "|---|---|---|---|---|"]
            for c in cs.columns:
                mean, lo, hi, won, p = summarize(s[c].values)
                out.append(f"| {c} | {mean:+.2f} | [{lo:+.2f}; {hi:+.2f}] | {won}/10 | {p:.4f} |")
            out.append("")
            seed_rows.append(s.reset_index().assign(dataset=ds, horizon=h))
            agg = g.groupby(["alpha", "attack_type"])[list(cs.columns)].agg(["mean", "sem"])
            agg.columns = [f"{a}|{b}" for a, b in agg.columns]
            cell_rows.append(agg.reset_index().assign(dataset=ds, horizon=h))
    cells = pd.concat(cell_rows)
    out += ["## Per cell, contrasts beyond 2 standard errors over seeds (descriptive): count of cells +/0/-", "",
            "| dataset, horizon | contrast | + | 0 | - |", "|---|---|---|---|---|"]
    names = [c.split("|")[0] for c in cells.columns if c.endswith("|mean")]
    for (ds, h), g in cells.groupby(["dataset", "horizon"], sort=False):
        for c in names:
            mu, se = g[f"{c}|mean"], g[f"{c}|sem"]
            out.append(f"| {ds} H={h} | {c} | {(mu > 2 * se).sum()} | {((mu <= 2 * se) & (mu >= -2 * se)).sum()} "
                       f"| {(mu < -2 * se).sum()} |")
    pd.concat(seed_rows).to_csv(f"{OUT}/per_seed.csv", index=False)
    cells.to_csv(f"{OUT}/per_cell.csv", index=False)
    text = "\n".join(out) + "\n"
    open(f"{OUT}/results.txt", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
