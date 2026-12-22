"""
Confirmation of the AND-OR memory interaction (results/p3_and_or_confirmation/PREREGISTRATION.md). 2 x 2, paired
by cell and seed, 19 cells, all arms in results/p3_and_or_confirmation:
    tri_all (AND, lam 2), tri_all_lam1 (AND, lam 1), tri_any (OR, lam 2), tri_any_lam1 (OR, lam 1).
Both rules use the same two signals (S_R and the server cosine), so the rule factor changes only how they combine.
Seeds: BloodMNIST 93-102, MNIST 93-112.

Primary contrast, per cell and seed, in p.p.: I = (tri_all - tri_all_lam1) - (tri_any - tri_any_lam1); unit of
analysis: the mean of I over the 19 cells per seed. Primary horizons: BloodMNIST H250, MNIST H150. Test: one-sided
Wilcoxon signed-rank (H1: I > 0), zero_method "wilcox", scipy's exact distribution when there are no ties or zeros
(else the normal approximation), one per dataset; Holm over the two datasets at alpha = 0.05. Reported with each
test: the mean, the two-sided t CI95, the one-sided t 95% lower bound and the number of seeds with I > 0. A seed with
any missing or non-finite primary value in any arm of a dataset is dropped from that dataset's test, in all four
arms, and reported.

Secondary (descriptive, no inference): the two simple memory effects, the arm means, AND - OR at each lambda,
BloodMNIST H150, the per-cell interaction beyond 2 standard errors over seeds, and, from the instrumented logs, the
honest effective sample size ESS_H, the Byzantine weight mass P_B, the bounded Byzantine share
S_B = ||G_B|| / (||G_B|| + ||G_H||), honest exclusion, Byzantine admission and fallback rates per arm, with the
AND - OR and lam 2 - lam 1 contrasts paired by cell and seed (rounds averaged within a job, cells within a seed,
t CI95 over seeds; undefined rounds left out and counted).

Writes results/p3_and_or_confirmation/analysis/{results.txt,per_seed.csv,per_cell.csv,mechanisms.csv}.

Usage: venv/bin/python -m scripts.p3_and_or_analysis [--no-mechanisms]
"""

import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

BASE = "results/p3_and_or_confirmation"
ARMS = {"and2": "tri_all", "and1": "tri_all_lam1", "or2": "tri_any", "or1": "tri_any_lam1"}
OUT = f"{BASE}/analysis"
KEY = ["alpha", "attack_type", "seed"]
HORIZONS = {"bloodmnist": [250, 150], "mnist": [150]}  # first = primary
SEEDS = {"bloodmnist": list(range(93, 103)), "mnist": list(range(93, 113))}
N_CELLS = 19
ALPHA = 0.05
MECH = {"ess_hon": "ESS_H", "mass_byz": "P_B", "share_sum": "S_B", "fp_rate": "honest_exclusion",
        "fn_rate": "byzantine_admission", "fallback": "fallback"}


def load(system, ds, horizons):
    fs = glob.glob(f"{BASE}/raw/{ds}/{system}/*_seed*.csv")
    fs = [f for f in fs if not f.endswith((".log.csv", ".rounds.csv"))]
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


def accuracy(out):
    primary, seed_rows, cell_rows = [], [], []
    for ds, hs in HORIZONS.items():
        seeds = SEEDS[ds]
        m = pd.DataFrame({k: load(v, ds, hs) for k, v in ARMS.items()}).reset_index()
        m = m[m.seed.isin(seeds)]
        m["mem_and"] = 100 * (m.and2 - m.and1)
        m["mem_or"] = 100 * (m.or2 - m.or1)
        m["I"] = m.mem_and - m.mem_or
        m["and_or_lam2"] = 100 * (m.and2 - m.or2)
        m["and_or_lam1"] = 100 * (m.and1 - m.or1)
        cols = list(ARMS) + ["mem_and", "mem_or", "I", "and_or_lam2", "and_or_lam1"]
        for h in hs:
            g = m[m["round"] == h]
            complete = g.groupby("seed").apply(
                lambda x: len(x) == N_CELLS and np.isfinite(x[list(ARMS)].values).all())
            kept = [s for s in seeds if complete.get(s, False)]
            dropped = [s for s in seeds if s not in kept]
            s = g[g.seed.isin(kept)].groupby("seed")[cols].mean()
            seed_rows.append(s.reset_index().assign(dataset=ds, horizon=h))
            c = g.groupby(["alpha", "attack_type"])[["mem_and", "mem_or", "I"]].agg(["mean", "sem"])
            c.columns = [f"{a}_{b}" for a, b in c.columns]
            c = c.reset_index()
            c["outcome"] = np.where(c.I_mean > 2 * c.I_sem, "I > 0",
                                    np.where(c.I_mean < -2 * c.I_sem, "I < 0", "tie"))
            cell_rows.append(c.assign(dataset=ds, horizon=h))
            v = s["I"].values
            mean, lo, hi, lower, pos = describe(v)
            simple = (f"memory in AND {s.mem_and.mean():+.2f}, in OR {s.mem_or.mean():+.2f}; AND - OR at lam 2 "
                      f"{s.and_or_lam2.mean():+.2f}, at lam 1 {s.and_or_lam1.mean():+.2f}; arms "
                      + ", ".join(f"{a} {s[a].mean():.4f}" for a in ARMS))
            if h == hs[0]:
                res = stats.wilcoxon(v, alternative="greater", zero_method="wilcox")
                primary.append(dict(dataset=ds, horizon=h, n=len(v), dropped=dropped, mean=mean, lo=lo, hi=hi,
                                    lower=lower, pos=pos, p=res.pvalue))
                out.append(f"- {ds} H={h} simple effects (descriptive): {simple}")
            else:
                out.append(f"- {ds} H={h} (secondary, descriptive): I {mean:+.2f} p.p., CI95 [{lo:+.2f}; {hi:+.2f}], "
                           f"{pos}/{len(v)} seeds > 0; {simple}")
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


def t_ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (v.mean() if len(v) else np.nan), np.nan, np.nan, len(v)
    lo, hi = stats.t.interval(0.95, len(v) - 1, loc=v.mean(), scale=stats.sem(v))
    return v.mean(), lo, hi, len(v)


def mechanisms(out):
    """Descriptive: per-round measures from the instrumented logs, with the definitions of
    scripts.p3_final_analysis (applied weights after the uniform fallback)."""
    from scripts import p3_final_analysis as pfa
    jobs = []
    for f in sorted(glob.glob(f"{BASE}/raw/*/*/*.log.csv.gz")):
        r = pfa.per_round(f)
        ds = r.dataset.iloc[0]
        if r.seed.iloc[0] not in SEEDS[ds]:
            continue
        r = r[r["round"] <= HORIZONS[ds][0]]
        row = {k: r[k].iloc[0] for k in ["dataset", "rule", "lam", "alpha", "attack_type", "seed"]}
        for col in MECH:
            row[col] = r[col].mean()  # NaN rounds (undefined) are skipped by mean()
        row["undef_ess"] = r["ess_hon"].isna().mean()
        row["undef_share"] = r["share_sum"].isna().mean()
        jobs.append(row)
    j = pd.DataFrame(jobs)
    j["lam"] = j["lam"].astype(int)
    rows = []
    for (ds, rule, lam), g in j.groupby(["dataset", "rule", "lam"]):
        for col, name in MECH.items():
            m, lo, hi, n = t_ci(g.groupby("seed")[col].mean())
            rows.append(dict(dataset=ds, contrast=f"{rule} lam{lam}", metric=name, n_seeds=n, mean=m, ci95_low=lo,
                             ci95_high=hi, undefined_fraction=(g.undef_ess.mean() if name == "ESS_H" else
                                                               g.undef_share.mean() if name == "S_B" else 0.0)))
    w = j.pivot_table(index=["dataset", "alpha", "attack_type", "seed"], columns=["rule", "lam"], values=list(MECH))
    for col, name in MECH.items():
        x = w[col]
        for label, d in [("and - or, lam2", x[("and", 2)] - x[("or", 2)]), ("and - or, lam1", x[("and", 1)] - x[("or", 1)]),
                         ("memory in and", x[("and", 2)] - x[("and", 1)]), ("memory in or", x[("or", 2)] - x[("or", 1)])]:
            for ds, dd in d.groupby(level="dataset"):
                m, lo, hi, n = t_ci(dd.groupby(level="seed").mean())
                rows.append(dict(dataset=ds, contrast=label, metric=name, n_seeds=n, mean=m, ci95_low=lo,
                                 ci95_high=hi, undefined_fraction=np.nan))
    t = pd.DataFrame(rows)
    t.to_csv(f"{OUT}/mechanisms.csv", index=False)
    out += ["## Mechanisms at the primary horizons (descriptive, t CI95 over seeds)", "",
            t.round(4).to_string(index=False), ""]


def main():
    os.makedirs(OUT, exist_ok=True)
    out = ["# Confirmation of the AND - OR memory interaction (BloodMNIST seeds 93-102, MNIST seeds 93-112)", "",
           "I = (tri_all lam2 - lam1) - (tri_any lam2 - lam1), p.p.; H1: I > 0", ""]
    accuracy(out)
    if "--no-mechanisms" not in sys.argv:
        mechanisms(out)
    text = "\n".join(out) + "\n"
    open(f"{OUT}/results.txt", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
