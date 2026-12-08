"""
Validation tables for the TRIAGE paper, built only from results already on disk. No training is run and no
frozen file or earlier analysis is changed.

Sources
  F3 (native server steps, seeds 62-71): results/f3_confirmation/raw/<dataset>/<system>/a<alpha>_<attack>_seed<s>.csv
  F4 (server step parity, seeds 62-71):  results/f4_learned/raw/<dataset>/<system>@stmedian/...
  Trigger backdoor (development seeds 72-76, H = 150): results/backdoor/raw and results/flame/raw
  Mechanisms (job-level rows written by scripts.p3_final_analysis): results/p3_final/
      honest_weight_concentration.csv and contribution_analysis.csv

Conventions
  Accuracy is the per-round value written by the grid at round == H (BloodMNIST H = 250, MNIST H = 150), a
  proportion in [0, 1]: the unweighted mean of the ten clients' local test accuracies. ASR is a proportion in
  [0, 1]. Missing values are NA, never zero. Means and CIs are over seeds: a seed's value is the mean of its
  cells, and the CI95 uses the t distribution over the seed values. Per-attack family summaries average the
  available alphas within a seed first; fltrust_aligned exists only at alpha 0.5.
  Mechanism measures: rounds averaged within a job (undefined rounds left out), cells within a seed, seeds
  within an arm; lambda 2 - lambda 1 contrasts are paired by seed and cell, within a campaign.

Writes results/p3_validation/*.csv and results/p3_validation/checks.txt.

Usage: venv/bin/python -m scripts.p3_validation
"""

import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

OUT = "results/p3_validation"
H = {"bloodmnist": 250, "mnist": 150}
SEEDS = list(range(62, 72))
ALPHAS = (0.05, 0.1, 0.5)
FAMILIES = ["gaussian_noise", "sign_flipping", "label_flipping", "trim_attack", "krum_collusion",
            "low_mag_backdoor", "fltrust_aligned"]
CELLS = [(a, t) for t in FAMILIES for a in ALPHAS if t != "fltrust_aligned" or a == 0.5]
PROTOCOLS = {"F3": ("results/f3_confirmation/raw", ""), "F4": ("results/f4_learned/raw", "@stmedian")}
NAME = re.compile(r"a(?P<alpha>[\d.]+)_(?P<attack>.+)_seed(?P<seed>\d+)\.csv$")
TRI = "tri_all"


def t_ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    m = v.mean()
    if n < 2:
        return m, np.nan, np.nan, n
    half = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return m, m - half, m + half, n


def read_runs(path, horizon, extra=("accuracy",)):
    rows = []
    for f in sorted(glob.glob(f"{path}/*.csv")):
        m = NAME.search(os.path.basename(f))
        d = pd.read_csv(f)
        last = int(d["round"].max())
        r = d[d["round"] == horizon]
        rec = {"alpha": float(m["alpha"]), "attack": m["attack"], "seed": int(m["seed"]), "last_round": last}
        for c in extra:
            rec[c] = float(r[c].iloc[0]) if len(r) and c in r else np.nan
        rec["status"] = "ok" if len(r) and np.isfinite(rec["accuracy"]) else f"incomplete (last round {last})"
        rows.append(rec)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- comparative runs and coverage
def comparative_runs():
    frames = []
    for proto, (base, tag) in PROTOCOLS.items():
        for ds, h in H.items():
            for d in sorted(glob.glob(f"{base}/{ds}/*")):
                name = os.path.basename(d)
                system = name[: -len(tag)] if tag and name.endswith(tag) else name
                root = 20 if system.endswith("@r20") else 100
                r = read_runs(d, h)
                frames.append(r.assign(dataset=ds, protocol=proto, defense=system, root=root, horizon=h))
    runs = pd.concat(frames, ignore_index=True)
    runs["asr"] = np.nan  # F3 and F4 log accuracy only; the grid's low_mag_backdoor has no trigger
    cols = ["dataset", "protocol", "defense", "root", "attack", "alpha", "seed", "horizon", "accuracy", "asr",
            "status", "last_round"]
    return runs[cols].sort_values(cols[:7]).reset_index(drop=True)


def coverage(runs):
    rows = []
    grid = {(a, t, s) for a, t in CELLS for s in SEEDS}
    defenses = sorted({(p, d) for p, d in zip(runs.protocol, runs.defense)})
    for ds in H:
        for proto in PROTOCOLS:
            for defense in sorted({d for p, d in defenses if p == proto}):
                r = runs[(runs.dataset == ds) & (runs.protocol == proto) & (runs.defense == defense)]
                if defense == "ceiling_fedavg10":
                    rows.append({"dataset": ds, "protocol": proto, "defense": defense, "expected": 30,
                                 "found": int((r.status == "ok").sum()), "missing": 30 - int((r.status == "ok").sum()),
                                 "note": "no-attack FedAvg ceiling: 3 alphas x 10 seeds, context only"})
                    continue
                have = {(a, t, s) for a, t, s, st in zip(r.alpha, r.attack, r.seed, r.status) if st == "ok"}
                miss = sorted(grid - have)
                rows.append({"dataset": ds, "protocol": proto, "defense": defense, "expected": len(grid),
                             "found": len(have & grid), "missing": len(miss),
                             "note": "complete" if not miss else "; ".join(f"a{a}_{t}_s{s}" for a, t, s in miss[:10])})
    all_def = sorted({d for d in runs.defense if d != "ceiling_fedavg10"})
    for ds in H:
        for proto in PROTOCOLS:
            present = set(runs[(runs.dataset == ds) & (runs.protocol == proto)].defense)
            for defense in all_def:
                if defense not in present:
                    other = [p for p in PROTOCOLS if p != proto][0]
                    rows.append({"dataset": ds, "protocol": proto, "defense": defense, "expected": 0, "found": 0,
                                 "missing": np.nan,
                                 "note": f"not part of the {proto} preregistered grid (run only in {other})"})
    return pd.DataFrame(rows)


def seed_means(r, value="accuracy"):
    return r.groupby("seed")[value].mean()


def comparative_summary(runs):
    rows = []
    adv = runs[(runs.attack != "none") & (runs.status == "ok")]
    for (ds, proto, defense), r in adv.groupby(["dataset", "protocol", "defense"]):
        m, lo, hi, n = t_ci(seed_means(r))
        rows.append({"dataset": ds, "protocol": proto, "defense": defense, "root": int(r.root.iloc[0]),
                     "horizon": H[ds], "n_cells": r.groupby(["alpha", "attack"]).ngroups, "n_seeds": n,
                     "mean_accuracy": m, "ci95_low": lo, "ci95_high": hi})
    ceil = runs[(runs.attack == "none") & (runs.status == "ok")]
    for (ds, proto, defense), r in ceil.groupby(["dataset", "protocol", "defense"]):
        m, lo, hi, n = t_ci(seed_means(r))
        rows.append({"dataset": ds, "protocol": proto, "defense": defense + " (no attack)", "root": np.nan,
                     "horizon": H[ds], "n_cells": r.alpha.nunique(), "n_seeds": n, "mean_accuracy": m,
                     "ci95_low": lo, "ci95_high": hi})
    return pd.DataFrame(rows)


def wide(runs, ds, proto):
    r = runs[(runs.dataset == ds) & (runs.protocol == proto) & (runs.attack != "none")]
    return r.pivot_table(index=["alpha", "attack", "seed"], columns="defense", values="accuracy")


def comparative_contrasts(runs):
    """TRIAGE minus each reference, paired by cell and seed, p.p.; one-sided Wilcoxon on the seed means and
    per-cell verdicts beyond 2 SE over seeds (descriptive)."""
    rows, cells = [], []
    for ds in H:
        for proto in PROTOCOLS:
            w = wide(runs, ds, proto)
            tri = TRI if TRI in w else None
            if tri is None:
                continue
            for ref in w.columns:
                if ref == tri or ref.endswith("@r20"):
                    continue
                diff = (w[tri] - w[ref]).dropna() * 100
                ps = diff.groupby("seed").mean()
                m, lo, hi, n = t_ci(ps)
                p = float(stats.wilcoxon(ps.values, alternative="greater").pvalue) if n > 1 else np.nan
                g = diff.groupby(["alpha", "attack"])
                c = pd.DataFrame({"mean": g.mean(), "se": g.std(ddof=1) / np.sqrt(g.count())})
                c["verdict"] = np.where(c["mean"] > 2 * c["se"], "win", np.where(c["mean"] < -2 * c["se"], "loss", "tie"))
                v = c.verdict.value_counts()
                rows.append({"dataset": ds, "protocol": proto, "candidate": tri, "reference": ref, "horizon": H[ds],
                             "n_seeds": n, "diff_pp": m, "ci95_low": lo, "ci95_high": hi,
                             "seeds_positive": int((ps > 0).sum()), "p_wilcoxon_greater": p,
                             "wins": int(v.get("win", 0)), "ties": int(v.get("tie", 0)), "losses": int(v.get("loss", 0))})
                for (a, t), x in c.iterrows():
                    cells.append({"dataset": ds, "protocol": proto, "reference": ref, "alpha": a, "attack": t,
                                  "diff_pp": x["mean"], "se_pp": x["se"], "verdict": x["verdict"]})
    return pd.DataFrame(rows), pd.DataFrame(cells)


# ---------------------------------------------------------------- per attack
def attack_summary(runs):
    rows = []
    adv = runs[(runs.attack != "none") & (runs.status == "ok")]
    for (ds, proto, defense, t, a), r in adv.groupby(["dataset", "protocol", "defense", "attack", "alpha"]):
        m, lo, hi, n = t_ci(r.accuracy)
        rows.append({"dataset": ds, "protocol": proto, "defense": defense, "attack": t, "alpha": a, "n_seeds": n,
                     "mean_accuracy": m, "ci95_low": lo, "ci95_high": hi,
                     "mean_asr": np.nan, "asr_ci95_low": np.nan, "asr_ci95_high": np.nan})
    return pd.DataFrame(rows)


def attack_family_summary(runs):
    rows = []
    adv = runs[(runs.attack != "none") & (runs.status == "ok")]
    for (ds, proto, defense, t), r in adv.groupby(["dataset", "protocol", "defense", "attack"]):
        m, lo, hi, n = t_ci(seed_means(r))
        rows.append({"dataset": ds, "protocol": proto, "defense": defense, "attack": t,
                     "alphas": ",".join(str(a) for a in sorted(r.alpha.unique())), "n_seeds": n,
                     "mean_accuracy": m, "ci95_low": lo, "ci95_high": hi})
    return pd.DataFrame(rows)


def attack_family_contrasts(runs):
    rows = []
    for ds in H:
        for proto in PROTOCOLS:
            w = wide(runs, ds, proto)
            for ref in w.columns:
                if ref == TRI or ref.endswith("@r20"):
                    continue
                diff = ((w[TRI] - w[ref]) * 100).dropna().reset_index()
                for t, d in diff.groupby("attack"):
                    m, lo, hi, n = t_ci(d.groupby("seed")[0].mean())
                    rows.append({"dataset": ds, "protocol": proto, "reference": ref, "attack": t, "n_seeds": n,
                                 "diff_pp": m, "ci95_low": lo, "ci95_high": hi})
    return pd.DataFrame(rows)


def backdoor_summary():
    """Trigger backdoor: separate development experiment (seeds 72-76, H = 150, both datasets)."""
    frames = []
    for base in ("results/backdoor/raw", "results/flame/raw"):
        for ds in H:
            for d in sorted(glob.glob(f"{base}/{ds}/*")):
                files = glob.glob(f"{d}/*backdoor_trigger*.csv")
                if not files:
                    continue
                r = read_runs(d, 150, extra=("accuracy", "asr"))
                r = r[r.attack == "backdoor_trigger"]
                frames.append(r.assign(dataset=ds, defense=os.path.basename(d), source=base))
    runs = pd.concat(frames, ignore_index=True)
    rows = []
    for (ds, defense, a, src), r in runs.groupby(["dataset", "defense", "alpha", "source"]):
        m, lo, hi, n = t_ci(r.accuracy)
        ma, alo, ahi, _ = t_ci(r.asr)
        rows.append({"dataset": ds, "defense": defense, "alpha": a, "horizon": 150,
                     "seeds": ",".join(map(str, sorted(r.seed))), "n_seeds": n, "mean_accuracy": m,
                     "ci95_low": lo, "ci95_high": hi, "mean_asr": ma, "asr_ci95_low": alo, "asr_ci95_high": ahi,
                     "asr_min": r.asr.min(), "asr_max": r.asr.max(), "source": src})
    return runs, pd.DataFrame(rows)


# ---------------------------------------------------------------- mechanisms
MECH_METRICS = {  # output name -> (source file, metric column, undefined-fraction column or None)
    "ESS_H": ("honest_weight_concentration", "ess_hon", "undef_ess"),
    "ESS_rel": ("honest_weight_concentration", "ess_rel", "undef_ess"),
    "P_B": ("contribution_analysis", "mass_byz", None),
    "S_B": ("contribution_analysis", "share_sum", "undef_share_sum"),
    "S_B_legacy_norm_of_sum": ("contribution_analysis", "share_norm", None),
    "honest_exclusion_rate": ("contribution_analysis", "fp_rate", None),
    "byzantine_admission_rate": ("contribution_analysis", "fn_rate", None),
    "fallback_rate": ("contribution_analysis", "fallback", None),
}


def load_jobs():
    out = {}
    for f in {v[0] for v in MECH_METRICS.values()}:
        d = pd.read_csv(f"results/p3_final/{f}.csv", low_memory=False)
        out[f] = d[d.level == "job"].copy()
    return out


def mech_tables(jobs):
    absolute, contrasts, per_seed = [], [], []
    for name, (src, metric, undef) in MECH_METRICS.items():
        j = jobs[src]
        v = j[j.metric == metric]
        u = j[j.metric == undef] if undef else None
        for (camp, ds, rule, lam, win), r in v.groupby(["campaign", "dataset", "rule", "lam", "window"]):
            lam = int(float(lam))
            ps = r.groupby("seed").value.mean()
            m, lo, hi, n = t_ci(ps)
            uf = np.nan
            if u is not None:
                uu = u[(u.campaign == camp) & (u.dataset == ds) & (u.rule == rule) & (u.lam.astype(float) == lam)
                       & (u.window == win)]
                uf = float(uu.value.mean())
            absolute.append({"campaign": camp, "dataset": ds, "rule": rule, "lambda": lam, "window": win,
                             "metric": name, "n_seeds": n, "mean": m, "ci95_low": lo, "ci95_high": hi,
                             "undefined_fraction": uf, "n_jobs": len(r)})
            for s, x in ps.items():
                per_seed.append({"campaign": camp, "dataset": ds, "rule": rule, "lambda": lam, "window": win,
                                 "metric": name, "seed": int(s), "value": x})
        for (camp, ds, rule, win), r in v.groupby(["campaign", "dataset", "rule", "window"]):
            lams = sorted({int(float(x)) for x in r.lam})
            if lams != [1, 2]:
                continue
            p = r.assign(lam=r.lam.astype(float).astype(int)).pivot_table(
                index=["alpha", "attack_type", "seed"], columns="lam", values="value")
            d = (p[2] - p[1]).dropna().groupby("seed").mean()
            m, lo, hi, n = t_ci(d)
            contrasts.append({"campaign": camp, "dataset": ds, "rule": rule, "window": win, "metric": name,
                              "n_seeds": n, "delta": m, "ci95_low": lo, "ci95_high": hi,
                              "seeds_positive": int((d > 0).sum())})
    return pd.DataFrame(absolute), pd.DataFrame(contrasts), pd.DataFrame(per_seed)


def reproduce_mech(jobs, absolute):
    """Compare the recomputed arm levels with the arm_overall rows written by scripts.p3_final_analysis."""
    rows = []
    for name, (src, metric, _) in MECH_METRICS.items():
        d = pd.read_csv(f"results/p3_final/{src}.csv", low_memory=False)
        d = d[(d.level == "arm_overall") & (d.metric == metric)]
        for _, x in d.iterrows():
            a = absolute[(absolute.campaign == x.campaign) & (absolute.dataset == x.dataset)
                         & (absolute.rule == x.rule) & (absolute["lambda"] == int(float(x.lam)))
                         & (absolute.window == x.window) & (absolute.metric == name)]
            if len(a):
                rows.append(abs(float(a["mean"].iloc[0]) - float(x.estimate)))
    return max(rows) if rows else np.nan, len(rows)


# ---------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    lines = []

    runs = comparative_runs()
    runs.drop(columns="last_round").to_csv(f"{OUT}/comparative_runs.csv", index=False)
    cov = coverage(runs)
    cov.to_csv(f"{OUT}/coverage.csv", index=False)
    summ = comparative_summary(runs)
    summ.to_csv(f"{OUT}/comparative_summary.csv", index=False)
    con, cells = comparative_contrasts(runs)
    con.to_csv(f"{OUT}/comparative_contrasts.csv", index=False)
    cells.to_csv(f"{OUT}/comparative_cells.csv", index=False)
    attack_summary(runs).to_csv(f"{OUT}/attack_summary.csv", index=False)
    attack_family_summary(runs).to_csv(f"{OUT}/attack_family_summary.csv", index=False)
    attack_family_contrasts(runs).to_csv(f"{OUT}/attack_family_contrasts.csv", index=False)
    bd_runs, bd = backdoor_summary()
    bd.to_csv(f"{OUT}/backdoor_summary.csv", index=False)

    lines.append(f"comparative runs: {len(runs)} files; status != ok: {(runs.status != 'ok').sum()}")
    lines.append(runs.groupby(["dataset", "protocol"]).size().to_string())
    lines.append(f"backdoor_trigger runs: {len(bd_runs)}; seeds {sorted(bd_runs.seed.unique())}")

    jobs = load_jobs()
    absolute, contrasts, per_seed = mech_tables(jobs)
    absolute.to_csv(f"{OUT}/mechanisms_absolute.csv", index=False)
    contrasts.to_csv(f"{OUT}/mechanisms_contrasts.csv", index=False)
    per_seed.to_csv(f"{OUT}/mechanisms_per_seed.csv", index=False)
    dmax, nrep = reproduce_mech(jobs, absolute)
    lines.append(f"mechanisms: max |recomputed - p3_final arm_overall| = {dmax:.2e} over {nrep} arm levels")

    with open(f"{OUT}/checks.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
