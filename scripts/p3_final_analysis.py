"""
Complementary descriptive analyses of P3, from the outputs and instrumented logs already in
results/p3_confirmation (campaign B, seeds 83-92) and results/p3_mechanisms (campaign A, seeds 62-71).
No training, no change to the frozen analyses. Every result is exploratory; the seed is the unit of
inference (rounds are averaged within a job, cells within a seed, then seeds are summarized with a t CI95).

Horizons: BloodMNIST H = 250, MNIST H = 150. Windows: rounds 1..H ("all") and H-49..H ("last50").

1. Honest weight concentration (per-client logs): memory counters h per group, admitted honest clients with
   h > 0, honest clients admitted and with positive applied weight, group weight masses, and the honest
   effective sample size ESS_H = (sum w_H)^2 / sum w_H^2 and ESS_H / N_H with positive weight (undefined when the
   honest mass is zero; the frequency of such rounds is reported).
2. Sensitivity of the confirmatory interaction I = (tri_all lam2 - lam1) - (cos_bin lam2 - lam1) to attack
   families: full grid, leave one family out (equal weight per cell) and additive contributions
   (sum of a family's cells / 19, which add up to the full-grid mean).
3. Admission, weight and vector contribution (per-round logs): rule decisions, masses, group contribution
   norms ||G_B||, ||G_H|| (G_g = sum_{i in g} w_i d_i / sum_i w_i, applied weights), ||G_B|| / ||G_H|| (median
   over the rounds of a job, summarized across jobs as log10; a job whose median is 0 is left out),
   ||G_B|| / (||G_B|| + ||G_H||), the formula of the earlier reports ||G_B|| / ||G_B + G_H||, cosines with the
   root, the cosine between the two groups reconstructed from G = G_B + G_H (undefined when a group has no
   weight or its norm is below 1e-6 times the other's, where the reconstruction is rounding error), fallback
   and accuracy.
4. Temporal dynamics of the priority cases: per-round means over seeds with pointwise t CI95 (per arm and
   for the lam2 - lam1 contrast paired by seed), and the
   lam2 - lam1 contrast in three windows (first 50 rounds, middle, last 50).

Writes results/p3_final/{honest_weight_concentration,interaction_attack_sensitivity,contribution_analysis,
temporal_analysis}.csv and results/p3_final/inventory.txt.

Usage: venv/bin/python -m scripts.p3_final_analysis
"""

import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

OUT = "results/p3_final"
H = {"bloodmnist": 250, "mnist": 150}
CAMPAIGNS = {"A": "results/p3_mechanisms", "B": "results/p3_confirmation"}
SYSTEMS = {  # system -> (rule, lambda)
    "sr_bin_lam1": ("sr", 1), "tri_any": ("or", 2), "tri_any_lam1": ("or", 1),
    "tri_all": ("and", 2), "tri_all_lam1": ("and", 1), "cos_bin": ("cos", 2), "cos_bin_lam1": ("cos", 1),
}
PAIRS = {("A", "or"): ("tri_any", "tri_any_lam1"), ("B", "and"): ("tri_all", "tri_all_lam1"),
         ("B", "cos"): ("cos_bin", "cos_bin_lam1")}
NAME = re.compile(r"raw/(?P<dataset>[^/]+)/(?P<system>[^/]+)/a(?P<alpha>[\d.]+)_(?P<attack>.+)_seed(?P<seed>\d+)"
                  r"\.log\.csv\.gz$")
FAMILIES = ["gaussian_noise", "sign_flipping", "label_flipping", "trim_attack", "krum_collusion",
            "low_mag_backdoor", "fltrust_aligned"]
CONC = ["h_hon_mean", "h_hon_median", "h_hon_q25", "h_hon_q75", "h_hon_q90", "h_byz_mean", "h_byz_max",
        "frac_hon_adm_hpos", "n_hon_adm", "n_hon_pos", "mass_hon", "mass_byz", "ess_hon", "ess_rel",
        "undef_ess"]
CONTRIB = ["fp_rate", "fn_rate", "mass_byz", "mass_hon", "norm_G_byz", "norm_G_hon", "ratio_BH", "share_sum",
           "share_norm", "cos_G_byz_root", "cos_G_hon_root", "cos_BH", "cos_G_root", "fallback", "accuracy",
           "undef_ratio", "undef_share_sum", "undef_cos_byz", "undef_cos_hon", "undef_cos_BH", "negl_cos_BH"]
CONTRIB_SUMMARY = [c if c != "ratio_BH" else "log10_ratio_BH" for c in CONTRIB]  # job medians, summarized in log10
SERIES = ["accuracy", "fp_rate", "fn_rate", "mass_byz", "h_hon_mean", "h_byz_mean", "ess_hon", "ess_rel",
          "share_sum", "fallback"]
PRIORITY = [  # (case, dataset, alpha, attack, campaign/systems)
    *[("gaussian_noise", ds, a, "gaussian_noise", "B") for ds in H for a in (0.05, 0.1, 0.5)],
    *[("low_mag_backdoor", "bloodmnist", a, "low_mag_backdoor", "A") for a in (0.05, 0.1)],
    *[("fltrust_aligned", ds, 0.5, "fltrust_aligned", c) for ds in H for c in ("A", "B")],
]
COS_TOL = 1e-6
MEDIAN_OVER_ROUNDS = {"ratio_BH"}  # unbounded; its mean over rounds is dominated by rounds with almost no honest weight
MIN_RATIO = 1e-6  # below it, the smaller group's norm is within rounding error of ||G||^2 - ||G_big||^2


def per_round(log_path):
    """One row per round up to H: concentration measures from the per-client log joined with the per-round
    group measures and the derived contribution ratios."""
    g = NAME.search(log_path).groupdict()
    h_max = H[g["dataset"]]
    c = pd.read_csv(log_path, usecols=["round", "is_byz", "included", "weight", "h"])
    c = c[c["round"] <= h_max]
    r = pd.read_csv(log_path.replace(".log.csv.gz", ".rounds.csv.gz"))
    r = r[r["round"] <= h_max].set_index("round")

    hon, byz = c[~c.is_byz], c[c.is_byz]
    gh, gb = hon.groupby("round"), byz.groupby("round")
    q = gh["h"].quantile([0.25, 0.5, 0.75, 0.9]).unstack()
    sw = gh["weight"].sum()
    sw2 = (hon.weight ** 2).groupby(hon["round"]).sum()
    n_pos = (hon.weight > 0).groupby(hon["round"]).sum()
    adm = hon[hon.included]
    n_adm = hon.included.groupby(hon["round"]).sum()
    n_adm_hpos = (adm.h > 0).groupby(adm["round"]).sum().reindex(n_adm.index, fill_value=0)
    ess = (sw ** 2 / sw2).where(sw > 0)
    d = pd.DataFrame({
        "h_hon_mean": gh["h"].mean(), "h_hon_median": q[0.5], "h_hon_q25": q[0.25], "h_hon_q75": q[0.75],
        "h_hon_q90": q[0.9], "h_byz_mean": gb["h"].mean(), "h_byz_max": gb["h"].max(),
        "frac_hon_adm_hpos": (n_adm_hpos / n_adm).where(n_adm > 0), "n_hon_adm": n_adm, "n_hon_pos": n_pos,
        "mass_hon_log": sw, "mass_byz_log": gb["weight"].sum(), "ess_hon": ess,
        "ess_rel": (ess / n_pos).where(sw > 0), "undef_ess": (sw <= 0).astype(float),
    })
    d = d.join(r)
    nb, nh, ng = d.norm_G_byz, d.norm_G_hon, d.norm_G
    d["ratio_BH"] = (nb / nh).where(nh > 0)
    d["share_sum"] = (nb / (nb + nh)).where((nb + nh) > 0)
    d["share_norm"] = (nb / ng).where(ng > 0)
    both = (nb > 0) & (nh > 0)
    comparable = both & (np.minimum(nb, nh) >= MIN_RATIO * np.maximum(nb, nh))
    raw_cos = (ng ** 2 - nb ** 2 - nh ** 2) / (2 * nb * nh)
    d["cos_BH_raw"] = raw_cos.where(both)
    d["cos_BH"] = raw_cos.where(comparable)
    d["negl_cos_BH"] = (both & ~comparable).astype(float)
    d["fallback"] = d.fallback.astype(float)
    for col, src in [("undef_ratio", "ratio_BH"), ("undef_share_sum", "share_sum"), ("undef_cos_byz", "cos_G_byz_root"),
                     ("undef_cos_hon", "cos_G_hon_root"), ("undef_cos_BH", "cos_BH")]:
        d[col] = d[src].isna().astype(float)
    d["mass_byz_diff"] = (d.mass_byz - d.mass_byz_log).abs()
    d["mass_hon_diff"] = (d.mass_hon - d.mass_hon_log).abs()
    d = d.reset_index()
    rule, lam = SYSTEMS[g["system"]]
    return d.assign(dataset=g["dataset"], system=g["system"], rule=rule, lam=lam, alpha=float(g["alpha"]),
                    attack_type=g["attack"], seed=int(g["seed"]), horizon=h_max)


def load_all():
    frames = []
    for camp, base in CAMPAIGNS.items():
        for f in sorted(glob.glob(f"{base}/raw/*/*/*.log.csv.gz")):
            frames.append(per_round(f).assign(campaign=camp))
    return pd.concat(frames, ignore_index=True)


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


ID = ["campaign", "dataset", "system", "rule", "lam", "alpha", "attack_type", "horizon", "seed"]


def job_means(rounds, metrics):
    """Per job and window: the mean over rounds of each metric (the median for ratio_BH; undefined rounds left
    out; undef_* and negl_* are fractions of rounds), and the number of rounds with a defined value."""
    out = []
    for window in ("all", "last50"):
        d = rounds if window == "all" else rounds[rounds["round"] > rounds.horizon - 50]
        g = d.groupby(ID)
        m = g[metrics].mean()
        for col in MEDIAN_OVER_ROUNDS & set(metrics):
            m[col] = g[col].median()
        n = g[metrics].count().add_prefix("nvalid_")
        if "ratio_BH" in metrics:
            m["log10_ratio_BH"] = np.log10(m.ratio_BH.where(m.ratio_BH > 0))
            n["nvalid_log10_ratio_BH"] = n.nvalid_ratio_BH
        out.append(m.join(n).reset_index().assign(window=window))
    return pd.concat(out, ignore_index=True)


def long_jobs(jobs, metrics):
    rows = jobs.melt(id_vars=ID + ["window"], value_vars=metrics, var_name="metric", value_name="value")
    nv = jobs.melt(id_vars=ID + ["window"], value_vars=[f"nvalid_{m}" for m in metrics], var_name="metric",
                   value_name="n_rounds_valid")
    nv["metric"] = nv.metric.str.replace("nvalid_", "", regex=False)
    rows = rows.merge(nv, on=ID + ["window", "metric"])
    return rows.assign(level="job", lam=rows.lam.astype(str))


def contrasts(jobs, metrics, acc_h):
    """lam2 - lam1 per seed and cell for each pair, then per cell (mean over seeds) and overall (mean over
    cells per seed, then over seeds). Includes the accuracy at the horizon (from the main CSV)."""
    rows = []
    keys = ["dataset", "alpha", "attack_type", "seed", "window"]
    for (camp, rule), (s2, s1) in PAIRS.items():
        a = jobs[(jobs.campaign == camp) & (jobs.system == s2)].set_index(keys)[metrics]
        b = jobs[(jobs.campaign == camp) & (jobs.system == s1)].set_index(keys)[metrics]
        diff = (a - b)
        acc = (acc_h.loc[(camp, s2)] - acc_h.loc[(camp, s1)]) * 100
        diff = diff.join(acc.rename("acc_H_pp"), on=["dataset", "alpha", "attack_type", "seed"])
        diff = diff.reset_index().assign(campaign=camp, rule=rule)
        rows.append(diff)
    return pd.concat(rows, ignore_index=True)


def summarize_contrasts(diff, metrics):
    cols = metrics + ["acc_H_pp"]
    base = ["campaign", "rule", "dataset", "window"]
    out = []
    seed_long = diff.melt(id_vars=base + ["alpha", "attack_type", "seed"], value_vars=cols, var_name="metric")
    out.append(seed_long.assign(level="contrast_seed_cell", estimate=seed_long.value).drop(columns="value"))
    for k, g in seed_long.groupby(base + ["alpha", "attack_type", "metric"]):
        m, lo, hi, n = t_ci(g.value)
        out.append(pd.DataFrame([dict(zip(base + ["alpha", "attack_type", "metric"], k), level="contrast_cell",
                                      estimate=m, ci_lo=lo, ci_hi=hi, n=n)]))
    per_seed = seed_long.groupby(base + ["seed", "metric"]).value.mean().reset_index()
    for k, g in per_seed.groupby(base + ["metric"]):
        m, lo, hi, n = t_ci(g.value)
        out.append(pd.DataFrame([dict(zip(base + ["metric"], k), level="contrast_overall", estimate=m,
                                      ci_lo=lo, ci_hi=hi, n=n, n_pos=int((g.value > 0).sum()))]))
    res = pd.concat(out, ignore_index=True)
    res["lam"] = "2-1"
    return res


def arm_summaries(jobs, metrics):
    """Per arm, cell and window: mean over seeds with t CI; and per arm overall (mean over cells per seed)."""
    out = []
    base = ["campaign", "dataset", "system", "rule", "lam", "window"]
    long = jobs.melt(id_vars=base + ["alpha", "attack_type", "seed"], value_vars=metrics, var_name="metric")
    for k, g in long.groupby(base + ["alpha", "attack_type", "metric"]):
        m, lo, hi, n = t_ci(g.value)
        out.append(dict(zip(base + ["alpha", "attack_type", "metric"], k), level="arm_cell", estimate=m,
                        ci_lo=lo, ci_hi=hi, n=n))
    per_seed = long.groupby(base + ["seed", "metric"]).value.mean().reset_index()
    for k, g in per_seed.groupby(base + ["metric"]):
        m, lo, hi, n = t_ci(g.value)
        out.append(dict(zip(base + ["metric"], k), level="arm_overall", estimate=m, ci_lo=lo, ci_hi=hi, n=n))
    res = pd.DataFrame(out)
    res["lam"] = res.lam.astype(str)
    return res


def accuracy_at_h():
    """Accuracy at the horizon for every instrumented arm, indexed by campaign, system, dataset, alpha,
    attack and seed."""
    rows = []
    for camp, base in CAMPAIGNS.items():
        for ds, h in H.items():
            for f in glob.glob(f"{base}/raw/{ds}/*/*_seed*.csv"):
                d = pd.read_csv(f, usecols=["system", "alpha", "attack_type", "seed", "round", "accuracy"])
                rows.append(d[d["round"] == h].assign(campaign=camp, dataset=ds))
    d = pd.concat(rows, ignore_index=True)
    return d.set_index(["campaign", "system", "dataset", "alpha", "attack_type", "seed"])["accuracy"]


def interaction_sensitivity(acc_h):
    """Section 2, campaign B: per seed and cell I in p.p., full-grid mean, leave-one-family-out means and
    additive family contributions."""
    b = acc_h.loc["B"]
    i = ((b.loc["tri_all"] - b.loc["tri_all_lam1"]) - (b.loc["cos_bin"] - b.loc["cos_bin_lam1"])) * 100
    i = i.rename("I").reset_index()
    out = [i.assign(level="seed_cell", analysis="cell", family=i.attack_type, estimate=i.I).drop(columns="I")]
    for ds, g in i.groupby("dataset"):
        n_cells = g.groupby("seed").size()
        assert (n_cells == 19).all(), n_cells
        full = g.groupby("seed").I.mean()
        rows = [("full_grid", "all", full)]
        for fam in FAMILIES:
            assert fam in set(g.attack_type), fam
            rows.append(("leave_out", fam, g[g.attack_type != fam].groupby("seed").I.mean()))
            rows.append(("contribution", fam, g[g.attack_type == fam].groupby("seed").I.sum() / 19))
        contrib_sum = sum(r[2] for r in rows if r[0] == "contribution")
        assert np.allclose(contrib_sum.values, full.values), "contributions must add up to the full grid"
        for analysis, fam, per_seed in rows:
            m, lo, hi, n = t_ci(per_seed)
            extra = {}
            if analysis == "leave_out":
                dm, dlo, dhi, _ = t_ci(per_seed - full)
                extra = dict(diff_vs_full=dm, diff_ci_lo=dlo, diff_ci_hi=dhi)
            if analysis == "contribution":
                extra = dict(share_of_full=m / full.mean(), n_cells=int((g.attack_type == fam).sum() / 10))
            out.append(pd.DataFrame([dict(dataset=ds, level="summary", analysis=analysis, family=fam, estimate=m,
                                          ci_lo=lo, ci_hi=hi, n=n, n_pos=int((per_seed > 0).sum()), **extra)]))
            out.append(pd.DataFrame({"dataset": ds, "level": "seed", "analysis": analysis, "family": fam,
                                     "seed": per_seed.index, "estimate": per_seed.values}))
    res = pd.concat(out, ignore_index=True)
    res["campaign"], res["horizon"] = "B", res.dataset.map(H)
    return res


def temporal(rounds):
    """Section 4: per-round means over seeds with pointwise t CI95, and window means of lam2 - lam1 per seed."""
    out = []
    for case, ds, alpha, attack, camp in PRIORITY:
        d = rounds[(rounds.dataset == ds) & (rounds.alpha == alpha) & (rounds.attack_type == attack)
                   & (rounds.campaign == camp)]
        for (system, rnd), g in d.groupby(["system", "round"]):
            for metric in SERIES:
                m, lo, hi, n = t_ci(g[metric])
                out.append((case, camp, ds, system, alpha, attack, "series", rnd, None, metric, m, lo, hi, n))
        for (camp_, rule), (s2, s1) in PAIRS.items():
            if camp_ != camp:
                continue
            a = d[d.system == s2].set_index(["round", "seed"])[SERIES]
            b = d[d.system == s1].set_index(["round", "seed"])[SERIES]
            diff = (a - b).reset_index()
            for rnd, g in diff.groupby("round"):
                for metric in SERIES:
                    m, lo, hi, n = t_ci(g[metric])
                    out.append((case, camp, ds, f"{rule} 2-1", alpha, attack, "series_contrast", rnd, None, metric,
                                m, lo, hi, n))
        h = H[ds]
        windows = {"first50": (1, 50), "middle": (51, h - 50), "last50": (h - 49, h)}
        for (camp_, rule), (s2, s1) in PAIRS.items():
            if camp_ != camp:
                continue
            for wname, (lo_r, hi_r) in windows.items():
                w = d[(d["round"] >= lo_r) & (d["round"] <= hi_r)]
                means = w.groupby(["system", "seed"])[SERIES].mean()
                for metric in SERIES:
                    for system in (s2, s1):
                        m, lo, hi, n = t_ci(means.loc[system][metric])
                        out.append((case, camp, ds, system, alpha, attack, "window_arm", None, wname, metric, m,
                                    lo, hi, n))
                    diff = means.loc[s2][metric] - means.loc[s1][metric]
                    m, lo, hi, n = t_ci(diff)
                    out.append((case, camp, ds, f"{rule} 2-1", alpha, attack, "window_contrast", None, wname,
                                metric, m, lo, hi, n))
    return pd.DataFrame(out, columns=["case", "campaign", "dataset", "system", "alpha", "attack_type", "level",
                                      "round", "window", "metric", "estimate", "ci_lo", "ci_hi", "n"]).assign(
        horizon=lambda x: x.dataset.map(H))


def inventory(rounds, acc_h):
    lines = ["# Inventory of the instrumented logs (rounds up to the horizon)", ""]
    g = rounds.groupby(["campaign", "dataset", "system"])
    jobs = pd.DataFrame({"jobs": rounds.drop_duplicates(ID).groupby(["campaign", "dataset", "system"]).size(),
                         "seeds": g.seed.nunique(), "cells": g.apply(lambda x: len(x.groupby(["alpha", "attack_type"]))),
                         "rounds_max": g["round"].max(), "rows": g.size()})
    lines.append(jobs.to_string())
    per_job = rounds.groupby(ID)["round"].agg(["min", "max", "size"])
    bad = per_job[(per_job["min"] != 1) | (per_job["max"] != per_job.index.get_level_values("horizon"))
                  | (per_job["size"] != per_job.index.get_level_values("horizon"))]
    lines += ["", f"jobs with missing or extra rounds up to H: {len(bad)}"]
    lines.append(f"max |mass from per-client weights - mass from per-round log|: "
                 f"byz {rounds.mass_byz_diff.max():.2e}, hon {rounds.mass_hon_diff.max():.2e}")
    raw_bad = (rounds.cos_BH_raw.abs() > 1 + COS_TOL).sum()
    kept_bad = (rounds.cos_BH.abs() > 1 + COS_TOL).sum()
    lines.append(f"cos(G_B, G_H) reconstructed: {rounds.cos_BH_raw.notna().sum()} rounds with both groups weighted; "
                 f"{int(rounds.negl_cos_BH.sum())} left undefined because the smaller group norm is below "
                 f"{MIN_RATIO} x the larger (all {raw_bad} values beyond |1| + {COS_TOL} are among them); "
                 f"{rounds.cos_BH.notna().sum()} defined, {kept_bad} beyond |1| + {COS_TOL}, "
                 f"max |cos| {rounds.cos_BH.abs().max():.4f}; no clipping")
    lines.append(f"clients per round: honest {int(rounds.n_hon_adm.max())} max admitted; "
                 f"accuracy at H available for {acc_h.notna().sum()} instrumented jobs")
    lines.append("")
    lines.append("Fields of the per-client log: round, client, per-signal raw/normalized/threshold/flag, included, "
                 "weight (applied, uniform 1/n on fallback rounds), h (after the update), reason, is_byz, "
                 "update_norm, weight_raw.")
    lines.append("Fields of the per-round log: mass_byz, norm_G_byz, cos_G_byz_root, n_byz_included, mass_hon, "
                 "norm_G_hon, cos_G_hon_root, n_hon_included, fp_rate, fn_rate, norm_G, norm_root, cos_G_root, "
                 "fallback, accuracy.")
    lines.append("Not stored: the update vectors; cos(G_B, G_H) is reconstructed from ||G||^2 = ||G_B||^2 + "
                 "||G_H||^2 + 2 G_B.G_H, and only where both groups have weight.")
    return "\n".join(lines) + "\n"


def main():
    os.makedirs(OUT, exist_ok=True)
    rounds = load_all()
    acc_h = accuracy_at_h()
    open(f"{OUT}/inventory.txt", "w").write(inventory(rounds, acc_h))

    rounds["mass_hon"], rounds["mass_byz"] = rounds.mass_hon.astype(float), rounds.mass_byz.astype(float)
    jobs_c = job_means(rounds, CONC)
    diff_c = contrasts(jobs_c, CONC, acc_h)
    conc = pd.concat([long_jobs(jobs_c, CONC), arm_summaries(jobs_c, CONC), summarize_contrasts(diff_c, CONC)],
                     ignore_index=True)
    conc.to_csv(f"{OUT}/honest_weight_concentration.csv", index=False)

    interaction_sensitivity(acc_h).to_csv(f"{OUT}/interaction_attack_sensitivity.csv", index=False)

    jobs_v = job_means(rounds, CONTRIB)
    diff_v = contrasts(jobs_v, CONTRIB_SUMMARY, acc_h)
    contrib = pd.concat([long_jobs(jobs_v, CONTRIB + ["log10_ratio_BH"]), arm_summaries(jobs_v, CONTRIB_SUMMARY),
                         summarize_contrasts(diff_v, CONTRIB_SUMMARY)], ignore_index=True)
    contrib.to_csv(f"{OUT}/contribution_analysis.csv", index=False)

    temporal(rounds).to_csv(f"{OUT}/temporal_analysis.csv", index=False)
    print(open(f"{OUT}/inventory.txt").read())


if __name__ == "__main__":
    main()
