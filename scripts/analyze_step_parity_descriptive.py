"""
Descriptive items of results/tri_all_step_parity/PLAN.md left out of the first pass, seeds 72-76, root 100:
  1. inclusion rates under parity vs native (Byzantine included = FN, honest excluded = FP), as in B1;
  2. late collapse with the D1 definition (MA10, 5 p.p., onset >= 60) on BloodMNIST up to 300 rounds.
Native runs = the B1 grid (results/inclusion_mechanism/raw), same VMs, cells, seeds, root and --log.
Not part of any decision rule. Writes results/tri_all_step_parity/analysis/descriptive.txt.

Usage: venv/bin/python -m scripts.analyze_step_parity_descriptive
"""

import glob

import numpy as np
import pandas as pd

from scripts.analyze_horizon500 import collapse

PAR, NAT = "results/tri_all_step_parity", "results/inclusion_mechanism"
SYSTEMS = ["tri_all", "cos_bin", "cosserver_only"]
KEY = ["alpha", "attack_type", "seed"]
HORIZON = {"bloodmnist": 300, "mnist": 150}


def sysdir(base, ds, system, parity):
    return f"{base}/raw/{ds}/{system}@stmedian" if parity else f"{base}/raw/{ds}/{system}"


def parse(path):
    name = path.rsplit("/", 1)[1].removesuffix(".log.csv.gz")
    a, rest = name.split("_", 1)
    attack, seed = rest.rsplit("_seed", 1)
    return float(a[1:]), attack, int(seed)


def rates(path_dir):
    rows = []
    for f in sorted(glob.glob(f"{path_dir}/*.log.csv.gz")):
        a, att, s = parse(f)
        x = pd.read_csv(f, usecols=["round", "client", "included", "is_byz"])
        byz, hon = x[x.is_byz], x[~x.is_byz]
        rows.append({"alpha": a, "attack_type": att, "seed": s,
                     "fn": byz.included.mean(), "fp": 1 - hon.included.mean()})
    d = pd.DataFrame(rows)
    assert len(d) == 95, (path_dir, len(d))
    return d


def collapses(path_dir, H):
    fs = [f for f in glob.glob(f"{path_dir}/*.csv") if not f.endswith(".log.csv")]
    d = pd.concat([pd.read_csv(f, usecols=KEY + ["round", "accuracy"]) for f in fs], ignore_index=True)
    rows = []
    for k, g in d.groupby(KEY):
        g = g[g["round"] <= H].set_index("round")["accuracy"].sort_index()
        assert len(g) == H, (path_dir, k)
        onset, _ = collapse(g)
        rows.append(dict(zip(KEY, k), onset=onset, collapsed=not np.isnan(onset)))
    return pd.DataFrame(rows)


def main():
    out = ["# Step parity, root 100: descriptive items (seeds 72-76)", ""]
    out.append("## 1. Inclusion rates over all rounds and cells (FN = Byzantine included, FP = honest excluded)")
    out.append("")
    out.append("| dataset | system | FN native | FN parity | FP native | FP parity |")
    out.append("|---|---|---|---|---|---|")
    by_alpha = []
    for ds in HORIZON:
        for s in SYSTEMS:
            n, p = rates(sysdir(NAT, ds, s, False)), rates(sysdir(PAR, ds, s, True))
            out.append(f"| {ds} | {s} | {n.fn.mean():.3f} | {p.fn.mean():.3f} | {n.fp.mean():.3f} | {p.fp.mean():.3f} |")
            for mode, d in (("native", n), ("parity", p)):
                g = d.groupby("alpha")[["fn", "fp"]].mean().reset_index()
                by_alpha.append(g.assign(dataset=ds, system=s, mode=mode))
    out += ["", "By alpha:", "",
            pd.concat(by_alpha).pivot_table(index=["dataset", "system", "alpha"], columns="mode",
                                            values=["fn", "fp"]).round(3).to_string(), ""]

    H = HORIZON["bloodmnist"]
    out.append(f"## 2. Collapses on BloodMNIST up to round {H} (D1 definition: MA10 drops >= 5 p.p. "
               "below its running max, onset >= 60)")
    out.append("")
    out.append("| system | runs with a collapse, native | parity | cells with >= 2/5 seeds, native | parity |")
    out.append("|---|---|---|---|---|")
    cells = []
    for s in SYSTEMS:
        n, p = collapses(sysdir(NAT, "bloodmnist", s, False), H), collapses(sysdir(PAR, "bloodmnist", s, True), H)
        cn = n.groupby(["alpha", "attack_type"]).collapsed.sum()
        cp = p.groupby(["alpha", "attack_type"]).collapsed.sum()
        out.append(f"| {s} | {n.collapsed.sum()}/95 | {p.collapsed.sum()}/95 | {(cn >= 2).sum()} | {(cp >= 2).sum()} |")
        cells.append(pd.DataFrame({"system": s, "native": cn, "parity": cp}).reset_index())
    c = pd.concat(cells)
    c = c[(c.native > 0) | (c.parity > 0)]
    out += ["", "Cells with any collapse (seeds out of 5):", "", c.to_string(index=False)]
    text = "\n".join(out) + "\n"
    with open(f"{PAR}/analysis/descriptive.txt", "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
