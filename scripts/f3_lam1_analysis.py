"""
Memory ablation on the F3 grid (results/f3_lam1/ADDENDUM.md): tri_all (lam = 2, results/f3_confirmation)
against tri_all_lam1 (lam = 1, results/f3_lam1), paired by cell and seed, seeds 62-71, 19 cells.
Unit of analysis: mean over the 19 cells per seed (10 pairs). Difference = lam 2 - lam 1 (positive = memory helps).
Two-sided Wilcoxon signed-rank and t CI95 over the 10 per-seed differences. Exploratory, outside any Holm family.
Per-cell wins/ties/losses beyond 2 standard errors over seeds, descriptive.
Writes results/f3_lam1/analysis/{results.txt,per_seed.csv,per_cell.csv}.

Usage: venv/bin/python -m scripts.f3_lam1_analysis
"""

import glob

import numpy as np
import pandas as pd
from scipy import stats

REF, ABL = ("results/f3_confirmation", "tri_all"), ("results/f3_lam1", "tri_all_lam1")
OUT = "results/f3_lam1/analysis"
KEY = ["alpha", "attack_type", "seed"]
HORIZONS = {"bloodmnist": [250, 150, 300], "mnist": [150]}  # first = primary
SEEDS = list(range(62, 72))


def load(base, system, ds, horizons):
    fs = [f for f in glob.glob(f"{base}/raw/{ds}/{system}/*.csv") if not f.endswith(".log.csv")]
    d = pd.concat([pd.read_csv(f, usecols=KEY + ["round", "accuracy"]) for f in fs], ignore_index=True)
    d = d[d["round"].isin(horizons)]
    assert sorted(d.seed.unique()) == SEEDS, (base, ds)
    n = d.groupby("round").size()
    assert (n == 190).all(), (base, ds, n.to_dict())
    return d


def main():
    out, seed_rows, cell_rows = ["# Memory ablation on the F3 grid: tri_all (lam = 2) - tri_all_lam1 (lam = 1)", ""], [], []
    out += ["| dataset, horizon | lam 2 | lam 1 | difference (p.p.) | CI95 | seeds won | Wilcoxon two-sided p |",
            "|---|---|---|---|---|---|---|"]
    for ds, hs in HORIZONS.items():
        m = load(*REF, ds, hs).merge(load(*ABL, ds, hs), on=KEY + ["round"], suffixes=("_2", "_1"))
        assert len(m) == 190 * len(hs)
        m["diff"] = 100 * (m.accuracy_2 - m.accuracy_1)
        for h in hs:
            g = m[m["round"] == h]
            s = g.groupby("seed")[["accuracy_2", "accuracy_1", "diff"]].mean()
            d = s["diff"].values
            lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
            p = stats.wilcoxon(d, alternative="two-sided").pvalue if np.any(d != 0) else 1.0
            tag = " (primary)" if h == hs[0] else ""
            out.append(f"| {ds} H={h}{tag} | {s.accuracy_2.mean():.4f} | {s.accuracy_1.mean():.4f} | {d.mean():+.2f} "
                       f"| [{lo:+.2f}; {hi:+.2f}] | {(d > 0).sum()}/10 | {p:.4f} |")
            seed_rows.append(s.reset_index().assign(dataset=ds, horizon=h))
            c = g.groupby(["alpha", "attack_type"])["diff"].agg(["mean", "sem"]).reset_index()
            c["outcome"] = np.where(c["mean"] > 2 * c["sem"], "lam2 better",
                                    np.where(c["mean"] < -2 * c["sem"], "lam1 better", "tie"))
            cell_rows.append(c.assign(dataset=ds, horizon=h))
    cells = pd.concat(cell_rows)
    out += ["", "Per cell (difference beyond 2 standard errors over seeds; descriptive):", "",
            cells.groupby(["dataset", "horizon"]).outcome.value_counts().unstack(fill_value=0).to_string(), "",
            cells[cells.outcome != "tie"].round(2).to_string(index=False)]
    pd.concat(seed_rows).to_csv(f"{OUT}/per_seed.csv", index=False)
    cells.to_csv(f"{OUT}/per_cell.csv", index=False)
    text = "\n".join(out) + "\n"
    open(f"{OUT}/results.txt", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
