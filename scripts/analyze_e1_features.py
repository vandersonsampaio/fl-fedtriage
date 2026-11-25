"""
E1 option 1 development analysis (results/e1_features_dev/PLAN.md).

Criterion on BloodMNIST features at H = 250: (1) the mean no-attack ceiling is above the pixel
logistic ceiling (results/horizon300, seeds 72-76); (2) tri_all - cos_bin, averaged over the 19
cells and the 3 seeds, is >= 0. CIFAR-10 features are descriptive.

Usage: venv/bin/python -m scripts.analyze_e1_features
"""

import glob
import os

import numpy as np
import pandas as pd

RAW = "results/e1_features_dev/raw"
PIX = "results/horizon300/raw/bloodmnist/ceiling_fedavg10"
OUT = "results/e1_features_dev"
H = 250


def load(pattern):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(pattern))], ignore_index=True)


def at(d, h):
    return d[d["round"] == h]


def main():
    lines = []
    p = lines.append
    d = load(f"{RAW}/*/*/*.csv")
    d["system"] = d["system"].str.replace("@stmedian", "", regex=False)
    pix = load(f"{PIX}/*.csv")

    # (1) ceiling
    p(f"## Ceiling (no attack), accuracy at H = {H}\n")
    feat_ceil = at(d[(d.dataset == "bloodmnist_r18") & (d.system == "ceiling_fedavg10")], H)
    pix_ceil = at(pix, H)
    t = pd.DataFrame({"features (seeds 115-117)": feat_ceil.groupby("alpha").accuracy.mean(),
                      "pixels (seeds 72-76)": pix_ceil.groupby("alpha").accuracy.mean()})
    t.loc["mean"] = t.mean()
    p(t.round(4).to_markdown() + "\n")
    c1 = feat_ceil.accuracy.mean() > pix_ceil.accuracy.mean()
    p(f"Criterion 1 (BloodMNIST): features {feat_ceil.accuracy.mean():.4f} vs pixels "
      f"{pix_ceil.accuracy.mean():.4f} -> {'PASS' if c1 else 'FAIL'}\n")
    cc = at(d[(d.dataset == "cifar10_r18") & (d.system == "ceiling_fedavg10")], H)
    p(f"CIFAR-10 features ceiling at H = {H} (descriptive): {cc.accuracy.mean():.4f} "
      f"({', '.join(f'a{a}: {v:.4f}' for a, v in cc.groupby('alpha').accuracy.mean().items())})\n")

    # (2) tri_all - cos_bin
    verdict = {}
    for ds in ["bloodmnist_r18", "cifar10_r18"]:
        x = d[(d.dataset == ds) & d.system.isin(["tri_all", "cos_bin"])]
        for h in [100, 150, 200, H, 300]:
            w = at(x, h).pivot_table(index=["alpha", "attack_type", "seed"], columns="system", values="accuracy")
            w["diff"] = w["tri_all"] - w["cos_bin"]
            if h == H:
                cell = w.groupby(["alpha", "attack_type"]).agg(tri_all=("tri_all", "mean"), cos_bin=("cos_bin", "mean"),
                                                               diff=("diff", "mean"))
                n_cells = len(cell)
                p(f"## {ds}: tri_all - cos_bin at H = {H} ({n_cells} cells x 3 seeds)\n")
                p(cell.round(4).to_markdown() + "\n")
                by_att = w.groupby("attack_type")["diff"].mean().sort_values()
                p("Mean difference by attack:\n\n" + by_att.round(4).to_frame().to_markdown() + "\n")
                pos = (cell["diff"] > 0).sum(); neg = (cell["diff"] < 0).sum()
                p(f"Cells tri_all > cos_bin: {pos}; < : {neg}; mean diff {w['diff'].mean():+.4f} "
                  f"(per-seed means {', '.join(f'{v:+.4f}' for v in w.groupby('seed')['diff'].mean())})\n")
                verdict[ds] = w["diff"].mean()
            p(f"{ds} H={h}: mean tri_all {w['tri_all'].mean():.4f}, cos_bin {w['cos_bin'].mean():.4f}, "
              f"diff {w['diff'].mean():+.4f}")
        p("")
    c2 = verdict["bloodmnist_r18"] >= 0
    p(f"Criterion 2 (BloodMNIST): mean diff {verdict['bloodmnist_r18']:+.4f} -> {'PASS' if c2 else 'FAIL'}\n")
    p(f"**Verdict: {'GO' if c1 and c2 else 'NO-GO'}**\n")

    # curves, for the horizon choice
    p("## Mean accuracy by round (all cells and seeds)\n")
    rounds = [50, 100, 150, 200, 250, 300]
    cur = d[d["round"].isin(rounds)].pivot_table(index=["dataset", "system"], columns="round", values="accuracy")
    p(cur.round(4).to_markdown() + "\n")

    # time
    p("## Time\n")
    tm = d.groupby(["dataset", "system"]).agg(job_sec=("sec", "mean"), server_sec_round=("server_sec", "mean"))
    p(tm.round(2).to_markdown() + "\n")
    with open(f"{OUT}/analysis.md", "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
