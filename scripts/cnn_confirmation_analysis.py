"""
Confirmation of AND, OR and memory on the small CNN (results/cnn_confirmation/PREREGISTRATION.md): BloodMNIST,
accuracy at round 250 in p.p., arms paired by cell and seed.
    cos_dist_all (AND, lam 2), cos_dist_all_lam1 (AND, lam 1), cos_dist_any (OR, lam 2), cos_dist_any_lam1 (OR, lam 1),
    cos_bin (server cosine alone, lam 2); references: fltrust, median, fedavg.

Unit: the contrast averaged over cells within each seed. One-sided Wilcoxon signed-rank tests, exact without ties or
zeros, else the normal approximation:
    H1: I = (AND lam 2 - AND lam 1) - (OR lam 2 - OR lam 1) > 0, 19 attack cells
    H2: AND lam 2 - cos_bin > -1, 19 attack cells
    H3: I > 0, the 16 attack cells without gaussian_noise
Holm over H1 and H2 at 0.05; H3 is tested at 0.05 only when both are confirmed.

Stops when a job of the five arms is missing. With --drop-incomplete, a seed without a finite value in any arm and
attack cell is dropped from the three tests and reported.

Descriptive: arms, contrasts, per attack, per alpha, per cell, leave-one-attack-out, attack-free cells, references,
and the group measures of the instrumented logs (rounds averaged within a job, jobs within a seed; undefined rounds
left out and counted): ESS_H = (sum w)^2 / sum w^2 over honest clients, P_B the Byzantine weight mass and
S_B = ||G_B|| / (||G_B|| + ||G_H||).

Writes <base>/analysis/{results.txt,tests.csv,per_seed.csv,per_cell.csv,mechanisms.csv}. --development runs the same
analysis on the development data (seeds 115-117) and writes to --out.

Usage: venv/bin/python -m scripts.cnn_confirmation_analysis [--drop-incomplete] [--development --out DIR]
"""

import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

BASE = "results/cnn_confirmation"
DEV = "results/cnn_dev"
SYSTEMS = {"and2": "cos_dist_all", "and1": "cos_dist_all_lam1", "or2": "cos_dist_any", "or1": "cos_dist_any_lam1",
           "cos2": "cos_bin", "fltrust": "fltrust", "median": "median", "fedavg": "fedavg"}
ARMS = ["and2", "and1", "or2", "or1", "cos2"]
REFS = ["fltrust", "median", "fedavg"]
KEY = ["alpha", "attack_type", "seed"]
ROUNDS, N_ATTACK, N_CLEAN = 250, 19, 3
MARGIN, ALPHA = 1.0, 0.05
CONTRASTS = ["I", "and2_cos2", "mem_and", "mem_or", "and_or_lam2", "and_or_lam1"]
MECH = {"fp_rate": "honest_exclusion", "fn_rate": "byzantine_admission", "fallback": "fallback",
        "ess_hon": "ESS_H", "mass_byz": "P_B", "share": "S_B"}


def folders(development):
    if development:
        d = {a: f"{DEV}/raw/bloodmnist/{SYSTEMS[a]}" for a in ARMS}
        return {**d, "cos2": "results/cnn_signals/raw/bloodmnist/cos_bin"}
    return {a: f"{BASE}/raw/bloodmnist/{s}" for a, s in SYSTEMS.items()}


def load(paths, seeds):
    """One row per cell and seed: each arm's accuracy at the last round and its mean over the last 10 (`_last10`), in
    percent. Missing or truncated jobs are NaN."""
    cols = {}
    for arm, path in paths.items():
        files = sorted(glob.glob(f"{path}/*_seed*.csv"))
        if not files:
            continue
        d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        d = d[d.seed.isin(seeds)]
        assert (d.model == "cnn").all() and (d.dataset == "bloodmnist").all(), arm
        full = d.groupby(KEY)["round"].transform(lambda r: sorted(r) == list(range(1, ROUNDS + 1))).astype(bool)
        d = d[full]
        cols[arm] = 100 * d[d["round"] == ROUNDS].set_index(KEY)["accuracy"]
        cols[f"{arm}_last10"] = 100 * d[d["round"] > ROUNDS - 10].groupby(KEY)["accuracy"].mean()
    missing = [a for a in ARMS if a not in cols]
    if missing:
        raise SystemExit(f"no jobs of {missing}: finish the jobs first")
    return pd.DataFrame(cols).reset_index()


def incomplete(m, seeds, attack_only):
    """Seeds without a finite value in every arm, at both horizons, over the expected cells."""
    cols = ARMS + [f"{a}_last10" for a in ARMS]
    bad = []
    for s in seeds:
        g = m[m.seed == s]
        n_attack, n_clean = (g.attack_type != "none").sum(), (g.attack_type == "none").sum()
        if attack_only:
            g = g[g.attack_type != "none"]
        ok = n_attack == N_ATTACK and (attack_only or n_clean == N_CLEAN) and np.isfinite(g[cols].values).all()
        if not ok:
            bad.append(s)
    return bad


def add_contrasts(m):
    for x in ["", "_last10"]:
        a = {k: m[f"{k}{x}"] for k in ARMS}
        m[f"mem_and{x}"] = a["and2"] - a["and1"]
        m[f"mem_or{x}"] = a["or2"] - a["or1"]
        m[f"I{x}"] = m[f"mem_and{x}"] - m[f"mem_or{x}"]
        m[f"and2_cos2{x}"] = a["and2"] - a["cos2"]
        m[f"and_or_lam2{x}"] = a["and2"] - a["or2"]
        m[f"and_or_lam1{x}"] = a["and1"] - a["or1"]
        for r in REFS:
            if r in m:
                m[f"and2_{r}{x}"] = a["and2"] - m[f"{r}{x}"]


def wilcoxon_greater(v):
    v = np.asarray(v, float)
    exact = (v != 0).all() and len(np.unique(np.abs(v))) == len(v)
    p = stats.wilcoxon(v, alternative="greater", zero_method="wilcox", method="exact" if exact else "asymptotic").pvalue
    return float(p), "exact" if exact else "normal approximation"


def hypothesis_tests(attack):
    """`attack`: attack cells of the kept seeds, with contrasts."""
    no_noise = attack[attack.attack_type != "gaussian_noise"]
    v = {"H1": (attack.groupby("seed")["I"].mean(), 0.0), "H2": (attack.groupby("seed")["and2_cos2"].mean(), -MARGIN),
         "H3": (no_noise.groupby("seed")["I"].mean(), 0.0)}
    rows = []
    for h, (x, null) in v.items():
        p, how = wilcoxon_greater(x - null)
        se = stats.sem(x)
        lo, hi = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=se)
        rows.append({"hypothesis": h, "n_seeds": len(x), "null": null, "mean": x.mean(), "ci95_low": lo, "ci95_high": hi,
                     "one_sided_lower": x.mean() - stats.t.ppf(0.95, len(x) - 1) * se, "seeds_above_null": (x > null).sum(),
                     "p": p, "distribution": how})
    t = pd.DataFrame(rows).set_index("hypothesis")
    first, second = t.loc[["H1", "H2"], "p"].sort_values().index
    t.loc[first, "p_holm"] = min(1.0, 2 * t.p[first])
    t.loc[second, "p_holm"] = max(t.p_holm[first], t.p[second])
    t["decision"] = np.where(t.p_holm < ALPHA, "confirmed", "not confirmed")
    if (t.loc[["H1", "H2"], "p_holm"] < ALPHA).all():
        t.loc["H3", "decision"] = "confirmed" if t.p["H3"] < ALPHA else "not confirmed"
    else:
        t.loc["H3", "decision"] = "not tested (H1 and H2 not both confirmed)"
    return t


def job_measures(task):
    arm, f = task
    alpha, rest = os.path.basename(f)[1:-len(".rounds.csv.gz")].split("_", 1)
    attack, seed = rest.rsplit("_seed", 1)
    r = pd.read_csv(f).set_index("round")
    c = pd.read_csv(f.replace(".rounds.", ".log."), usecols=["round", "is_byz", "weight"])
    c = c[~c.is_byz]
    total, squares = c.groupby("round")["weight"].sum(), (c.weight ** 2).groupby(c["round"]).sum()
    r["ess_hon"] = (total ** 2 / squares).where(total > 0)
    norms = r.norm_G_byz + r.norm_G_hon
    r["share"] = (r.norm_G_byz / norms).where(norms > 0)
    r["fallback"] = r["fallback"].astype(float)
    return {"arm": arm, "attack_type": attack, "seed": int(seed), "alpha": float(alpha),
            **{k: r[k].mean() for k in MECH}, **{f"undef_{k}": r[k].isna().mean() for k in MECH}}


def mechanisms(paths, seeds):
    tasks = [(a, f) for a in ARMS for f in sorted(glob.glob(f"{paths[a]}/*.rounds.csv.gz"))]
    with ProcessPoolExecutor(4) as ex:
        j = pd.DataFrame(ex.map(job_measures, tasks, chunksize=16))
    j = j[j.seed.isin(seeds)]
    j["cells"] = np.where(j.attack_type == "none", "attack-free", "attack")
    rows = []
    for (cells, arm), g in j.groupby(["cells", "arm"], sort=False):
        for k, name in MECH.items():
            s = g.groupby("seed")[k].mean()
            rows.append({"cells": cells, "arm": arm, "metric": name, "mean": s.mean(), "sd_seeds": s.std(),
                         "undefined_fraction": g[f"undef_{k}"].mean()})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--drop-incomplete", action="store_true")
    p.add_argument("--development", action="store_true")
    p.add_argument("--out")
    a = p.parse_args()
    if a.development and not a.out:
        p.error("--development needs --out")
    seeds = list(range(115, 118)) if a.development else list(range(130, 140))
    out_dir = a.out or f"{BASE}/analysis"
    paths = folders(a.development)

    m = load(paths, seeds)
    bad = incomplete(m, seeds, attack_only=a.drop_incomplete)
    if bad and not a.drop_incomplete:
        raise SystemExit(f"incomplete seeds {bad}: finish the jobs first")
    add_contrasts(m)
    kept = m[~m.seed.isin(bad)]
    attack, clean = kept[kept.attack_type != "none"], kept[kept.attack_type == "none"]
    tests = hypothesis_tests(attack)
    refs = [r for r in REFS if r in m]
    names = ARMS + refs + CONTRASTS + [f"and2_{r}" for r in refs]
    last = [f"{x}_last10" for x in names]

    def summary(d, cols):
        s = d.groupby("seed")[cols].mean()
        return pd.DataFrame({"mean": s.mean(), "sd_seeds": s.std(), "min": s.min(), "max": s.max()}).round(2).to_string()

    pd.set_option("display.width", 250)
    out = [f"# AND, OR and memory on the CNN, BloodMNIST, seeds {seeds[0]}-{seeds[-1]}"
           + (" (DEVELOPMENT DATA, confirms nothing)" if a.development else ""), "",
           f"Accuracy in %, contrasts in p.p., round {ROUNDS}. Seeds dropped: {bad or 'none'}.", "",
           "## Tests", "", tests.round(4).to_string(), "",
           "## Descriptive: attack cells", "", summary(attack, names), "",
           "## Descriptive: attack cells, mean of the last 10 rounds", "", summary(attack, last), "",
           "## Descriptive: attack-free cells", "", summary(clean, names), "",
           "## Descriptive: per attack", "", kept.groupby("attack_type")[names].mean().round(2).to_string(), "",
           "## Descriptive: per alpha, attack cells", "", attack.groupby("alpha")[names].mean().round(2).to_string(), "",
           "## Descriptive: leaving out one attack", "",
           pd.DataFrame({x: attack[attack.attack_type != x].groupby("seed")[["I", "and2_cos2"]].mean().mean()
                         for x in sorted(attack.attack_type.unique())}).T.round(2).to_string(), ""]
    if refs:
        counts = m[refs].notna().sum()
        out += ["## References: jobs read, of " + str(len(seeds) * (N_ATTACK + N_CLEAN)), "", counts.to_string(), ""]
    mech = mechanisms(paths, [s for s in seeds if s not in bad])
    for cells, g in mech.groupby("cells", sort=False):
        for value in ["mean", "undefined_fraction"]:
            out += [f"## Descriptive: group measures, {cells} cells, {value}", "",
                    g.pivot(index="metric", columns="arm", values=value).reindex(MECH.values()).round(4).to_string(), ""]

    os.makedirs(out_dir, exist_ok=True)
    tests.to_csv(f"{out_dir}/tests.csv")
    pd.concat([d.groupby("seed")[names + last].mean().assign(cells=c) for d, c in
               [(attack, "attack"), (clean, "attack-free")]]).reset_index().to_csv(f"{out_dir}/per_seed.csv", index=False)
    cell = kept.groupby(["alpha", "attack_type"])[names].agg(["mean", "sem"])
    cell.columns = [f"{x}_{y}" for x, y in cell.columns]
    cell.reset_index().to_csv(f"{out_dir}/per_cell.csv", index=False)
    mech.to_csv(f"{out_dir}/mechanisms.csv", index=False)
    text = "\n".join(out) + "\n"
    with open(f"{out_dir}/results.txt", "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
