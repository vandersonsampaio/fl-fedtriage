"""
Confirmation of the memory x rule interaction (results/p3_confirmation/PREREGISTRATION.md). 2 x 2, paired by cell
and seed, seeds 83-92, 19 cells, both datasets, all arms in results/p3_confirmation:
    tri_all (lam 2), tri_all_lam1 (lam 1), cos_bin (lam 2), cos_bin_lam1 (lam 1).
Primary contrast, per cell and seed, in p.p.: I = (tri_all - tri_all_lam1) - (cos_bin - cos_bin_lam1); unit of
analysis: the mean of I over the 19 cells per seed (10 values per dataset). Primary horizons: BloodMNIST H250,
MNIST H150. Test: one-sided Wilcoxon signed-rank (H1: I > 0), zero_method "wilcox", scipy's exact distribution when
there are no ties or zeros (else the normal approximation), one per dataset; Holm over the two datasets at
alpha = 0.05. Reported with each test: the mean, the two-sided t CI95, the one-sided t 95% lower bound and the number
of seeds with I > 0. A seed with any missing or non-finite primary value in any arm of a dataset is dropped from that
dataset's test, in all four arms, and reported.
Secondary (descriptive, no inference): the two simple memory effects and the arm means, BloodMNIST H150 and H300,
and the per-cell interaction beyond 2 standard errors over seeds.
Writes results/p3_confirmation/analysis/{results.txt,per_seed.csv,per_cell.csv}.

Usage: venv/bin/python -m scripts.p3_confirmation_analysis
"""

import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

BASE = "results/p3_confirmation"
ARMS = {"tri2": "tri_all", "tri1": "tri_all_lam1", "cos2": "cos_bin", "cos1": "cos_bin_lam1"}
OUT = f"{BASE}/analysis"
KEY = ["alpha", "attack_type", "seed"]
HORIZONS = {"bloodmnist": [250, 150, 300], "mnist": [150]}  # first = primary
SEEDS = list(range(83, 93))
N_CELLS = 19
ALPHA = 0.05


def load(system, ds, horizons):
    fs = glob.glob(f"{BASE}/raw/{ds}/{system}/*_seed*.csv")
    d = pd.concat([pd.read_csv(f, usecols=KEY + ["round", "accuracy"]) for f in fs], ignore_index=True)
    return d[d["round"].isin(horizons)].set_index(KEY + ["round"])["accuracy"]


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - k) * pvals[i]))
        adj[i] = running
    return adj


def describe(v):
    lo, hi = stats.t.interval(0.95, len(v) - 1, loc=v.mean(), scale=stats.sem(v))
    lower = v.mean() - stats.t.ppf(0.95, len(v) - 1) * stats.sem(v)
    return v.mean(), lo, hi, lower, int((v > 0).sum())


def main():
    os.makedirs(OUT, exist_ok=True)
    out = ["# Confirmation of the memory x rule interaction (seeds 83-92)", "",
           "I = (tri_all lam2 - lam1) - (cos_bin lam2 - lam1), p.p.; H1: I > 0", ""]
    primary, seed_rows, cell_rows = [], [], []
    for ds, hs in HORIZONS.items():
        m = pd.DataFrame({k: load(v, ds, hs) for k, v in ARMS.items()}).reset_index()
        m = m[m.seed.isin(SEEDS)]
        m["mem_tri"] = 100 * (m.tri2 - m.tri1)
        m["mem_cos"] = 100 * (m.cos2 - m.cos1)
        m["I"] = m.mem_tri - m.mem_cos
        for h in hs:
            g = m[m["round"] == h]
            complete = g.groupby("seed").apply(
                lambda x: len(x) == N_CELLS and np.isfinite(x[list(ARMS)].values).all())
            kept = [s for s in SEEDS if complete.get(s, False)]
            dropped = [s for s in SEEDS if s not in kept]
            s = g[g.seed.isin(kept)].groupby("seed")[list(ARMS) + ["mem_tri", "mem_cos", "I"]].mean()
            seed_rows.append(s.reset_index().assign(dataset=ds, horizon=h))
            c = g.groupby(["alpha", "attack_type"])[["mem_tri", "mem_cos", "I"]].agg(["mean", "sem"])
            c.columns = [f"{a}_{b}" for a, b in c.columns]
            c = c.reset_index()
            c["outcome"] = np.where(c.I_mean > 2 * c.I_sem, "I > 0",
                                    np.where(c.I_mean < -2 * c.I_sem, "I < 0", "tie"))
            cell_rows.append(c.assign(dataset=ds, horizon=h))
            v = s["I"].values
            mean, lo, hi, lower, pos = describe(v)
            if h == hs[0]:
                res = stats.wilcoxon(v, alternative="greater", zero_method="wilcox")
                primary.append(dict(dataset=ds, horizon=h, n=len(v), dropped=dropped, mean=mean, lo=lo, hi=hi,
                                    lower=lower, pos=pos, p=res.pvalue))
            else:
                out.append(f"- {ds} H={h} (secondary, descriptive): I {mean:+.2f} p.p., CI95 [{lo:+.2f}; {hi:+.2f}], "
                           f"{pos}/{len(v)} seeds > 0; memory in tri_all {s.mem_tri.mean():+.2f}, in cos_bin "
                           f"{s.mem_cos.mean():+.2f}; arms " + ", ".join(f"{a} {s[a].mean():.4f}" for a in ARMS))
            if h == hs[0]:
                out.append(f"- {ds} H={h} simple effects (descriptive): memory in tri_all {s.mem_tri.mean():+.2f}, "
                           f"in cos_bin {s.mem_cos.mean():+.2f}; arms "
                           + ", ".join(f"{a} {s[a].mean():.4f}" for a in ARMS))
    adj = holm(np.array([r["p"] for r in primary]))
    out += ["", "## Primary tests (Holm over the two datasets, alpha = 0.05)", "",
            "| dataset, horizon | seeds | mean I (p.p.) | CI95 | one-sided 95% lower bound | seeds > 0 | p | Holm p "
            "| confirmed |", "|---|---|---|---|---|---|---|---|---|"]
    for r, pa in zip(primary, adj):
        drop = f" (dropped {r['dropped']})" if r["dropped"] else ""
        out.append(f"| {r['dataset']} H={r['horizon']} | {r['n']}{drop} | {r['mean']:+.2f} | [{r['lo']:+.2f}; "
                   f"{r['hi']:+.2f}] | {r['lower']:+.2f} | {r['pos']}/{r['n']} | {r['p']:.4f} | {pa:.4f} "
                   f"| {'yes' if pa < ALPHA else 'no'} |")
    cells = pd.concat(cell_rows)
    out += ["", "## Per cell, I beyond 2 standard errors over seeds (descriptive)", "",
            cells.groupby(["dataset", "horizon"]).outcome.value_counts().unstack(fill_value=0).to_string(), ""]
    pd.concat(seed_rows).to_csv(f"{OUT}/per_seed.csv", index=False)
    cells.to_csv(f"{OUT}/per_cell.csv", index=False)
    text = "\n".join(out) + "\n"
    open(f"{OUT}/results.txt", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
