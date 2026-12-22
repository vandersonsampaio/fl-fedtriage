"""
Memory x rule interaction on the F3 grid (results/f3_cos_lam1/ADDENDUM.md). 2x2, paired by cell and seed,
seeds 62-71, 19 cells, both datasets:
    tri_all       (lam = 2)  results/f3_confirmation
    tri_all_lam1  (lam = 1)  results/f3_lam1
    cos_bin       (lam = 2)  results/f3_confirmation
    cos_bin_lam1  (lam = 1)  results/f3_cos_lam1
Per cell and seed: memory effect of each rule = lam 2 - lam 1; interaction = (tri_all effect) - (cos_bin effect),
positive = the memory helps tri_all more than cos_bin. Unit of analysis: mean over the cells per seed (10 pairs).
Two-sided Wilcoxon signed-rank and t CI95 over the per-seed values, for the interaction (primary) and for each
simple effect. Sensitivity (descriptive): the same contrasts without the cell fltrust_aligned alpha 0.5, where the
uniform-weight fallback of cos_bin is concentrated under lam = 2. Per-cell interaction beyond 2 standard errors,
descriptive. Exploratory, outside any Holm family.
Writes results/f3_cos_lam1/analysis/{results.txt,per_seed.csv,per_cell.csv}.

Usage: venv/bin/python -m scripts.f3_cos_lam1_analysis
"""

import glob

import numpy as np
import pandas as pd
from scipy import stats

ARMS = {
    "tri2": ("results/f3_confirmation", "tri_all"),
    "tri1": ("results/f3_lam1", "tri_all_lam1"),
    "cos2": ("results/f3_confirmation", "cos_bin"),
    "cos1": ("results/f3_cos_lam1", "cos_bin_lam1"),
}
OUT = "results/f3_cos_lam1/analysis"
KEY = ["alpha", "attack_type", "seed"]
HORIZONS = {"bloodmnist": [250, 150, 300], "mnist": [150]}  # first = primary
SEEDS = list(range(62, 72))
SENS_DROP = (0.5, "fltrust_aligned")


def load(base, system, ds, horizons):
    fs = [f for f in glob.glob(f"{base}/raw/{ds}/{system}/*.csv") if not f.endswith(".log.csv")]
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


def main():
    out = ["# Memory x rule interaction on the F3 grid", "",
           "interaction = (tri_all lam2 - lam1) - (cos_bin lam2 - lam1); positive = memory helps tri_all more", ""]
    seed_rows, cell_rows = [], []
    for subset in ("all cells", "without fltrust_aligned a0.5 (sensitivity)"):
        out += [f"## {subset}", "",
                "| dataset, horizon | tri2 | tri1 | cos2 | cos1 | contrast | mean (p.p.) | CI95 | seeds > 0 | Wilcoxon p |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for ds, hs in HORIZONS.items():
            m = pd.DataFrame({k: load(*v, ds, hs) for k, v in ARMS.items()}).reset_index()
            assert len(m) == 190 * len(hs) and not m.isna().any().any()
            if subset != "all cells":
                m = m[~((m.alpha == SENS_DROP[0]) & (m.attack_type == SENS_DROP[1]))]
            m["mem_tri"] = 100 * (m.tri2 - m.tri1)
            m["mem_cos"] = 100 * (m.cos2 - m.cos1)
            m["interaction"] = m.mem_tri - m.mem_cos
            for h in hs:
                g = m[m["round"] == h]
                s = g.groupby("seed")[["tri2", "tri1", "cos2", "cos1", "mem_tri", "mem_cos", "interaction"]].mean()
                tag = " (primary)" if h == hs[0] else ""
                for c in ("interaction", "mem_tri", "mem_cos"):
                    mean, lo, hi, won, p = summarize(s[c].values)
                    means = (f"{s.tri2.mean():.4f} | {s.tri1.mean():.4f} | {s.cos2.mean():.4f} | {s.cos1.mean():.4f}"
                             if c == "interaction" else " | | | ")
                    out.append(f"| {ds} H={h}{tag} | {means} | {c} | {mean:+.2f} | [{lo:+.2f}; {hi:+.2f}] "
                               f"| {won}/10 | {p:.4f} |")
                seed_rows.append(s.reset_index().assign(dataset=ds, horizon=h, subset=subset))
                if subset == "all cells":
                    c = g.groupby(["alpha", "attack_type"])[["mem_tri", "mem_cos", "interaction"]].agg(["mean", "sem"])
                    c.columns = [f"{a}_{b}" for a, b in c.columns]
                    c = c.reset_index()
                    c["outcome"] = np.where(c.interaction_mean > 2 * c.interaction_sem, "tri_all gains more",
                                            np.where(c.interaction_mean < -2 * c.interaction_sem,
                                                     "cos_bin gains more", "tie"))
                    cell_rows.append(c.assign(dataset=ds, horizon=h))
        out.append("")
    cells = pd.concat(cell_rows)
    out += ["## Per cell, interaction beyond 2 standard errors over seeds (descriptive)", "",
            cells.groupby(["dataset", "horizon"]).outcome.value_counts().unstack(fill_value=0).to_string(), "",
            cells[["dataset", "horizon", "alpha", "attack_type", "mem_tri_mean", "mem_cos_mean",
                   "interaction_mean", "interaction_sem", "outcome"]].round(2).to_string(index=False)]
    pd.concat(seed_rows).to_csv(f"{OUT}/per_seed.csv", index=False)
    cells.to_csv(f"{OUT}/per_cell.csv", index=False)
    text = "\n".join(out) + "\n"
    open(f"{OUT}/results.txt", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
