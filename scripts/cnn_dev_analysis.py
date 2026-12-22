"""
Development of AND and OR with the server cosine and the median distance on the small CNN (BloodMNIST, seeds
115-117). 2 x 2, paired by cell and seed:
    cos_dist_all (AND, lam 2), cos_dist_all_lam1 (AND, lam 1), cos_dist_any (OR, lam 2), cos_dist_any_lam1 (OR, lam 1).
The reference cos_bin (cosine alone, lam 2) is read from results/cnn_signals.

Gate, on the accuracy at round 250 in p.p., unit = the mean over the 19 attack cells per seed, point estimates:
    1. I = (AND lam 2 - AND lam 1) - (OR lam 2 - OR lam 1), mean over seeds > 0
    2. AND lam 2 - cos_bin, mean over seeds >= -1

Descriptive: simple memory effects, AND - OR at each lambda, the mean accuracy of rounds 241-250, per-attack and
per-cell contrasts, the attack-free cells, and the per-round group measures of the four arms (rounds averaged within
a job, jobs within a seed): honest exclusion, Byzantine admission, fallback, the honest effective sample size
ESS_H = (sum w)^2 / sum w^2, the Byzantine weight mass P_B and S_B = ||G_B|| / (||G_B|| + ||G_H||). Undefined rounds
are left out of the averages and their fraction is reported.

Stops if any of the 22 cells of any arm and seed is missing, incomplete or non-finite.
Writes results/cnn_dev/analysis/{results.txt,per_seed.csv,per_cell.csv,mechanisms.csv}.

Usage: venv/bin/python -m scripts.cnn_dev_analysis
"""

import glob
import os

import numpy as np
import pandas as pd

BASE = "results/cnn_dev"
OUT = f"{BASE}/analysis"
RAW = f"{BASE}/raw/bloodmnist"
ARMS = {"and2": f"{RAW}/cos_dist_all", "and1": f"{RAW}/cos_dist_all_lam1", "or2": f"{RAW}/cos_dist_any",
        "or1": f"{RAW}/cos_dist_any_lam1", "cos2": "results/cnn_signals/raw/bloodmnist/cos_bin"}
KEY = ["alpha", "attack_type", "seed"]
SEEDS = [115, 116, 117]
ROUNDS = 250
N_ATTACK, N_CLEAN = 19, 3
MARGIN = -1.0
CONTRASTS = {"I": "interaction", "and2_cos2": "AND lam2 - cos_bin", "mem_and": "memory in AND",
             "mem_or": "memory in OR", "and_or_lam2": "AND - OR, lam2", "and_or_lam1": "AND - OR, lam1"}
MECH = {"fp_rate": "honest_exclusion", "fn_rate": "byzantine_admission", "fallback": "fallback",
        "ess_hon": "ESS_H", "mass_byz": "P_B", "share": "S_B"}


def load_accuracy():
    """One row per cell and seed, with each arm's accuracy at round 250 and its mean over rounds 241-250 (suffix
    `_last10`), in percent."""
    cols = {}
    for arm, path in ARMS.items():
        d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{path}/*_seed*.csv"))], ignore_index=True)
        d = d[d.seed.isin(SEEDS)]
        assert (d.model == "cnn").all() and (d.dataset == "bloodmnist").all(), arm
        g = d.groupby(KEY)
        assert (g["round"].apply(lambda r: sorted(r) == list(range(1, ROUNDS + 1)))).all(), f"{arm}: rounds"
        cols[arm] = 100 * d[d["round"] == ROUNDS].set_index(KEY)["accuracy"]
        cols[f"{arm}_last10"] = 100 * d[d["round"] > ROUNDS - 10].groupby(KEY)["accuracy"].mean()
    m = pd.DataFrame(cols)
    assert np.isfinite(m.values).all(), "missing or non-finite cells"
    m = m.reset_index()
    for seed in SEEDS:
        clean = m[m.seed == seed].attack_type == "none"
        assert (~clean).sum() == N_ATTACK and clean.sum() == N_CLEAN, f"seed {seed}: cells"
    return m


def add_contrasts(m, suffix=""):
    a = {k: m[f"{k}{suffix}"] for k in ARMS}
    m[f"mem_and{suffix}"] = a["and2"] - a["and1"]
    m[f"mem_or{suffix}"] = a["or2"] - a["or1"]
    m[f"I{suffix}"] = m[f"mem_and{suffix}"] - m[f"mem_or{suffix}"]
    m[f"and2_cos2{suffix}"] = a["and2"] - a["cos2"]
    m[f"and_or_lam2{suffix}"] = a["and2"] - a["or2"]
    m[f"and_or_lam1{suffix}"] = a["and1"] - a["or1"]


def table(per_seed, names):
    t = per_seed[names].T
    t.columns = [f"seed {s}" for s in per_seed.index]
    t["mean"] = t.mean(axis=1)
    return t.round(2).to_string()


def mechanisms():
    jobs = []
    for arm in ["and2", "and1", "or2", "or1"]:
        for f in sorted(glob.glob(f"{ARMS[arm]}/*.rounds.csv.gz")):
            alpha, rest = os.path.basename(f)[1:-len(".rounds.csv.gz")].split("_", 1)
            attack, seed = rest.rsplit("_seed", 1)
            r = pd.read_csv(f).set_index("round")
            c = pd.read_csv(f.replace(".rounds.", ".log."), usecols=["round", "is_byz", "weight"])
            w = c[~c.is_byz].groupby("round")["weight"]
            total, squares = w.sum(), w.agg(lambda x: (x ** 2).sum())
            r["ess_hon"] = (total ** 2 / squares).where(total > 0)
            norms = r.norm_G_byz + r.norm_G_hon
            r["share"] = (r.norm_G_byz / norms).where(norms > 0)
            r["fallback"] = r["fallback"].astype(float)
            assert len(r) == ROUNDS, f
            jobs.append({"arm": arm, "alpha": float(alpha), "attack_type": attack, "seed": int(seed),
                         **{k: r[k].mean() for k in MECH}, **{f"undef_{k}": r[k].isna().mean() for k in MECH}})
    j = pd.DataFrame(jobs)
    assert len(j) == 4 * len(SEEDS) * (N_ATTACK + N_CLEAN)
    j["cells"] = np.where(j.attack_type == "none", "attack-free", "attack")
    rows = []
    for (cells, arm), g in j.groupby(["cells", "arm"], sort=False):
        for k, name in MECH.items():
            s = g.groupby("seed")[k].mean()
            rows.append({"cells": cells, "arm": arm, "metric": name, "mean": s.mean(),
                         **{f"seed_{x}": s[x] for x in SEEDS}, "undefined_fraction": g[f"undef_{k}"].mean()})
    return pd.DataFrame(rows), j


def main():
    os.makedirs(OUT, exist_ok=True)
    pd.set_option("display.width", 220)
    m = load_accuracy()
    for suffix in ["", "_last10"]:
        add_contrasts(m, suffix)
    attack, clean = m[m.attack_type != "none"], m[m.attack_type == "none"]
    values = [c for c in m.columns if c not in KEY]
    s, s0 = attack.groupby("seed")[values].mean(), clean.groupby("seed")[values].mean()
    names = list(CONTRASTS)
    i, nonworse = s["I"].mean(), s["and2_cos2"].mean()

    out = ["# AND and OR with the median distance on the CNN (BloodMNIST, seeds 115-117): development data", "",
           "Accuracy in %, contrasts in p.p.; 3 seeds, 22 paired cells per seed in every arm.", "",
           "## Gate (round 250, mean of the 19 attack cells)", "",
           f"1. interaction I: {i:+.3f} (needs > 0): {'PASS' if i > 0 else 'FAIL'}",
           f"2. AND lam2 - cos_bin: {nonworse:+.3f} (needs >= {MARGIN:g}): {'PASS' if nonworse >= MARGIN else 'FAIL'}",
           "", table(s, ["I", "and2_cos2"]), "",
           "## Descriptive: arms and contrasts, round 250, attack cells", "", table(s, list(ARMS) + names), "",
           "## Descriptive: mean of rounds 241-250, attack cells", "",
           table(s, [f"{x}_last10" for x in list(ARMS) + names]), "",
           "## Descriptive: attack-free cells, round 250", "", table(s0, list(ARMS) + names), "",
           "## Descriptive: per attack, round 250 (mean over alpha and seeds)", "",
           m.groupby("attack_type")[list(ARMS) + names].mean().round(2).to_string(), "",
           "## Descriptive: per attack, mean of rounds 241-250", "",
           m.groupby("attack_type")[[f"{x}_last10" for x in names]].mean().round(2).to_string(), "",
           "## Descriptive: per alpha, attack cells, round 250", "",
           attack.groupby("alpha")[list(ARMS) + names].mean().round(2).to_string(), "",
           "## Descriptive: interaction without one attack, round 250", "",
           "\n".join(f"without {a}: I {attack[attack.attack_type != a].groupby('seed')['I'].mean().mean():+.2f}, "
                     f"AND lam2 - cos_bin {attack[attack.attack_type != a].groupby('seed')['and2_cos2'].mean().mean():+.2f}"
                     for a in sorted(attack.attack_type.unique())), ""]
    mech, jobs = mechanisms()
    for cells, g in mech.groupby("cells", sort=False):
        out += [f"## Descriptive: group measures, {cells} cells (means over rounds, jobs and seeds)", "",
                g.pivot(index="metric", columns="arm", values="mean")[["and2", "and1", "or2", "or1"]]
                .reindex(MECH.values()).round(4).to_string(), "", "undefined fraction of rounds:",
                g.pivot(index="metric", columns="arm", values="undefined_fraction")[["and2", "and1", "or2", "or1"]]
                .reindex(MECH.values()).round(4).to_string(), ""]
    out += ["## Descriptive: Byzantine admission per attack", "",
            jobs[jobs.attack_type != "none"].pivot_table(index="attack_type", columns="arm", values="fn_rate")
            [["and2", "and1", "or2", "or1"]].round(3).to_string(), ""]

    pd.concat([s.assign(cells="attack"), s0.assign(cells="attack-free")]).reset_index().to_csv(
        f"{OUT}/per_seed.csv", index=False)
    m.groupby(["alpha", "attack_type"])[values].agg(["mean", "std"]).pipe(
        lambda c: c.set_axis([f"{a}_{b}" for a, b in c.columns], axis=1)).reset_index().to_csv(
        f"{OUT}/per_cell.csv", index=False)
    mech.to_csv(f"{OUT}/mechanisms.csv", index=False)
    text = "\n".join(out) + "\n"
    with open(f"{OUT}/results.txt", "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
