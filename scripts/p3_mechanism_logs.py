"""
Descriptive summary of the instrumented TRIAGE runs (`--instrument`, *.rounds.csv.gz): per dataset, system, alpha and
attack, the means over seeds and rounds of the fraction of honest clients excluded (fp_rate), of Byzantine clients
included (fn_rate), the Byzantine weight mass, the norm of the Byzantine effective contribution relative to the
aggregated update, the cosines of the group contributions with the root direction (NaN, i.e. a group without
weight, left out of the mean and counted in `byz_null`), and the fallback rate. Over all rounds and over the last 50
rounds of the run. No inference, no causal reading.

Usage: venv/bin/python -m scripts.p3_mechanism_logs results/p3_mechanisms [results/p3_confirmation ...]
Writes <dir>/analysis/mechanism_{cells,overall}.csv for each directory.
"""

import glob
import os
import re
import sys

import pandas as pd

NAME = re.compile(r"raw/(?P<dataset>[^/]+)/(?P<system>[^/]+)/a(?P<alpha>[\d.]+)_(?P<attack>.+)_seed(?P<seed>\d+)"
                  r"\.rounds\.csv\.gz$")
COLS = ["fp_rate", "fn_rate", "mass_byz", "byz_share", "cos_G_byz_root", "cos_G_hon_root", "cos_G_root",
        "byz_null", "fallback"]


def load(base):
    rows = []
    for f in sorted(glob.glob(f"{base}/raw/*/*/*.rounds.csv.gz")):
        g = NAME.search(f).groupdict()
        d = pd.read_csv(f)
        d["byz_share"] = d.norm_G_byz / d.norm_G.where(d.norm_G > 0)
        d["byz_null"] = d.cos_G_byz_root.isna().astype(float)
        d["fallback"] = d.fallback.astype(float)
        d["last50"] = d["round"] > d["round"].max() - 50
        rows.append(d.assign(dataset=g["dataset"], system=g["system"], alpha=float(g["alpha"]),
                             attack_type=g["attack"], seed=int(g["seed"])))
    return pd.concat(rows, ignore_index=True) if rows else None


def main():
    for base in sys.argv[1:]:
        d = load(base)
        if d is None:
            print(f"{base}: no instrumented runs")
            continue
        os.makedirs(f"{base}/analysis", exist_ok=True)
        parts = []
        for window, g in (("all", d), ("last50", d[d.last50])):
            per_seed = g.groupby(["dataset", "system", "alpha", "attack_type", "seed"])[COLS].mean()
            cells = per_seed.groupby(["dataset", "system", "alpha", "attack_type"]).mean()
            parts.append(cells.reset_index().assign(window=window))
        cells = pd.concat(parts)
        cells.to_csv(f"{base}/analysis/mechanism_cells.csv", index=False)
        overall = cells.groupby(["window", "dataset", "system"])[COLS].mean()
        overall.reset_index().to_csv(f"{base}/analysis/mechanism_overall.csv", index=False)
        print(f"== {base}\n{overall.round(4).to_string()}\n")


if __name__ == "__main__":
    main()
