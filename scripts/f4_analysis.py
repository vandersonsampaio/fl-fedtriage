"""
Runs the tests of `results/f4_learned/PREREGISTRATION.md` (block F4): tri_all@par against the learned
defenses and fltrust@par on seeds 62-71, and the server-cost hypotheses C1 and C2.

Inputs:
  --raw   per-round accuracy of the grid, <raw>/<dataset>/<system>@stmedian/a<alpha>_<attack>_seed<seed>.csv
  --cost  per-round server time of the isolated cost runs, same layout (column server_sec, pretrain_sec)
Outputs (in --out): results.txt, per_seed.csv, per_cell.csv, cost.csv.

Usage:
  venv/bin/python -m scripts.f4_analysis --raw results/f4_learned/raw --cost results/f4_learned/cost/raw \
      --out results/f4_learned/analysis
"""

import argparse
import glob
import os
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

SEEDS = list(range(62, 72))
COST_SEEDS = [62, 63, 64]
COST_CELLS = [(0.1, "sign_flipping"), (0.5, "gaussian_noise")]
TAG = "@stmedian"
LEARNED = ["gradf", "fedstrategist", "adaaggrl", "tars", "adabfl"]
TRI, FLT, RND = "tri_all", "fltrust", "random"
GRID = LEARNED + [RND, TRI, FLT]
COST_SYSTEMS = ["tri_all", "cos_bin", "sr_bin", "cosserver_only", "fltrust", "fedavg", "flame"] + LEARNED + [RND]
HORIZONS = {"bloodmnist": [150, 250, 300], "mnist": [150]}
PRIMARY_H = {"bloodmnist": 250, "mnist": 150}
N_CELLS = 19
MARGIN = 1.0
KEY = ["alpha", "attack_type", "seed"]


def read_dir(path: str, cols: List[str]) -> pd.DataFrame:
    fs = [f for f in glob.glob(f"{path}/*.csv") if not f.endswith(".log.csv")]
    if not fs:
        return pd.DataFrame(columns=KEY + cols)
    return pd.concat([pd.read_csv(f, usecols=KEY + cols) for f in fs], ignore_index=True)


def load_grid(raw: str, dataset: str, partial: bool) -> Dict[int, pd.DataFrame]:
    """Wide table per horizon: index (alpha, attack_type, seed), one column per system (accuracy in p.p.)."""
    out = {}
    frames = {s: read_dir(f"{raw}/{dataset}/{s}{TAG}", ["round", "accuracy"]) for s in GRID}
    for h in HORIZONS[dataset]:
        cols = {}
        for s, d in frames.items():
            x = d[(d["round"] == h) & d.seed.isin(SEEDS)].set_index(KEY)["accuracy"] * 100
            if len(x) != N_CELLS * len(SEEDS) and not partial:
                raise SystemExit(f"{dataset} {s} H={h}: {len(x)} runs, expected {N_CELLS * len(SEEDS)}")
            cols[s] = x
        out[h] = pd.DataFrame(cols)
    return out


def per_seed(w: pd.DataFrame, a: str, b: str) -> pd.Series:
    m = w[[a, b]].dropna()
    return (m[a] - m[b]).groupby(level="seed").mean()


def ci(x: np.ndarray, level: float):
    n = len(x)
    m, se = float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(n))
    t = stats.t.ppf(0.5 + level / 2, n - 1)
    return m, m - t * se, m + t * se


def wilcoxon_greater(x: np.ndarray) -> float:
    return np.nan if np.allclose(x, 0) else float(stats.wilcoxon(x, alternative="greater").pvalue)


def holm(p: pd.Series) -> pd.Series:
    order = p.sort_values()
    k = len(order)
    adj = np.minimum(np.maximum.accumulate([(k - i) * v for i, v in enumerate(order.values)]), 1.0)
    return pd.Series(adj, index=order.index).reindex(p.index)


def summarize(d: pd.Series, level: float = 0.95) -> dict:
    m, lo, hi = ci(d.values, level)
    return {"mean": m, "lo": lo, "hi": hi, "n_seeds": len(d), "seeds_pos": int((d > 0).sum())}


def accuracy_tests(grids: Dict[str, Dict[int, pd.DataFrame]], lines: List[str]):
    rows, cells = [], []
    best = {ds: max(LEARNED, key=lambda s: grids[ds][PRIMARY_H[ds]][s].mean()) for ds in grids}
    lines.append("Best learned defense (highest overall mean at the primary horizon): "
                 + ", ".join(f"{ds} {best[ds]}" for ds in grids))

    def row(ds, h, name, d, level=0.95, **extra):
        rows.append({"dataset": ds, "H": h, "contrast": name, **summarize(d, level), **extra})
        return rows[-1]

    # L1
    w = grids["bloodmnist"][250]
    d = per_seed(w, TRI, best["bloodmnist"])
    r = row("bloodmnist", 250, f"L1: tri_all - best learned ({best['bloodmnist']})", d, p=wilcoxon_greater(d.values))
    l1 = r["p"] < 0.05
    lines.append(f"L1 (BloodMNIST, H=250): tri_all - {best['bloodmnist']} = {r['mean']:+.2f} p.p. "
                 f"[{r['lo']:+.2f}; {r['hi']:+.2f}], {r['seeds_pos']}/10 seeds, one-sided Wilcoxon p = {r['p']:.4f} -> "
                 + ("HOLDS" if l1 else "does not hold"))
    # L2
    wm = grids["mnist"][150]
    d = per_seed(wm, TRI, best["mnist"])
    p_ni = float(stats.ttest_1samp(d.values, -MARGIN, alternative="greater").pvalue)
    p_hi = float(stats.ttest_1samp(d.values, MARGIN, alternative="less").pvalue)
    r = row("mnist", 150, f"L2: tri_all - best learned ({best['mnist']})", d, level=0.90, p=p_ni, p_tost=max(p_ni, p_hi))
    l2 = p_ni < 0.05
    lines.append(f"L2 (MNIST, H=150): tri_all - {best['mnist']} = {r['mean']:+.2f} p.p., CI90 [{r['lo']:+.2f}; {r['hi']:+.2f}], "
                 f"non-inferiority (> -{MARGIN:g}) one-sided t p = {p_ni:.4f}, TOST p = {max(p_ni, p_hi):.4f} -> "
                 + ("HOLDS" if l2 else "does not hold"))
    # L3-L8
    fam = {f"L{3 + i}": s for i, s in enumerate(LEARNED)}
    fam["L8"] = FLT
    ps, ds_ = {}, {}
    for hyp, ref in fam.items():
        ds_[hyp] = per_seed(w, TRI, ref)
        ps[hyp] = wilcoxon_greater(ds_[hyp].values)
    adj = holm(pd.Series(ps))
    lines.append("L3-L8 (BloodMNIST, H=250, one-sided Wilcoxon, Holm over the six):")
    for hyp, ref in fam.items():
        r = row("bloodmnist", 250, f"{hyp}: tri_all - {ref}", ds_[hyp], p=ps[hyp], p_holm=adj[hyp])
        lines.append(f"  {hyp} tri_all - {ref}: {r['mean']:+.2f} [{r['lo']:+.2f}; {r['hi']:+.2f}], {r['seeds_pos']}/10, "
                     f"p = {ps[hyp]:.4f}, Holm p = {adj[hyp]:.4f} -> " + ("holds" if adj[hyp] < 0.05 else "does not hold"))
    lines.append(f"R1 against the learned defenses: {'HOLDS' if l1 and l2 else 'DOES NOT HOLD'} (L1 and L2)")

    # Descriptive
    lines.append("Descriptive:")
    for ds, hs in HORIZONS.items():
        for h in hs:
            w = grids[ds][h]
            for s in LEARNED:
                for ref in (FLT, RND):
                    row(ds, h, f"{s} - {ref}", per_seed(w, s, ref))
            r = row(ds, h, f"best learned ({best[ds]}) - fltrust", per_seed(w, best[ds], FLT))
            lines.append(f"  {ds} H={h}: best learned ({best[ds]}) - fltrust = {r['mean']:+.2f} [{r['lo']:+.2f}; {r['hi']:+.2f}]")
            if ds == "bloodmnist" and h != 250:
                for s in LEARNED + [FLT]:
                    r = row(ds, h, f"tri_all - {s}", per_seed(w, TRI, s))
                lines.append(f"  {ds} H={h}: tri_all - {best[ds]} = "
                             f"{summarize(per_seed(w, TRI, best[ds]))['mean']:+.2f}, tri_all - fltrust = "
                             f"{summarize(per_seed(w, TRI, FLT))['mean']:+.2f}")
            if ds == "mnist":
                r = row(ds, h, "tri_all - fltrust (CI90)", per_seed(w, TRI, FLT), level=0.90)
                lines.append(f"  mnist H=150: tri_all - fltrust = {r['mean']:+.2f}, CI90 [{r['lo']:+.2f}; {r['hi']:+.2f}]")
                for s in LEARNED:
                    row(ds, h, f"tri_all - {s}", per_seed(w, TRI, s))
            # per cell: wins/ties/losses of tri_all against the best learned defense, beyond 2 SE over seeds
            diff = (w[TRI] - w[best[ds]]).dropna()
            g = diff.groupby(level=["alpha", "attack_type"])
            c = pd.DataFrame({"mean": g.mean(), "se": g.std(ddof=1) / np.sqrt(g.size())})
            c["result"] = np.where(c["mean"] > 2 * c["se"], "win", np.where(c["mean"] < -2 * c["se"], "loss", "tie"))
            for (a, t), v in c.iterrows():
                cells.append({"dataset": ds, "H": h, "alpha": a, "attack_type": t, "vs": best[ds], **v.to_dict()})
            n = c.result.value_counts()
            lines.append(f"  {ds} H={h}: per cell against {best[ds]}: {n.get('win', 0)} wins, {n.get('tie', 0)} ties, "
                         f"{n.get('loss', 0)} losses")
    return pd.DataFrame(rows), pd.DataFrame(cells)


def cost_tests(cost: str, lines: List[str], partial: bool) -> pd.DataFrame:
    rows = []
    for ds in HORIZONS:
        for s in COST_SYSTEMS:
            d = read_dir(f"{cost}/{ds}/{s}{TAG}", ["round", "server_sec", "pretrain_sec"])
            for (a, t, seed), g in d.groupby(KEY):
                if (a, t) not in COST_CELLS or seed not in COST_SEEDS:
                    continue
                g = g.sort_values("round")
                rows.append({"dataset": ds, "system": s, "alpha": a, "attack_type": t, "seed": seed,
                             "server_sec_median": float(g[(g["round"] >= 6) & (g["round"] <= 30)].server_sec.median()),
                             "pretrain_sec": float(g.pretrain_sec.iloc[0])})
    c = pd.DataFrame(rows)
    expected = len(COST_CELLS) * len(COST_SEEDS)
    lines.append("Cost (server seconds per round, median over rounds 6-30, isolated runs):")
    ok_c1 = True
    for ds in HORIZONS:
        x = c[c.dataset == ds].pivot_table(index=KEY, columns="system", values="server_sec_median")
        for s in COST_SYSTEMS:
            if s not in x or x[s].count() != expected:
                if not partial:
                    raise SystemExit(f"cost {ds} {s}: {x[s].count() if s in x else 0} runs, expected {expected}")
        summary = ", ".join(f"{s} {x[s].median():.3f}" for s in COST_SYSTEMS if s in x)
        lines.append(f"  {ds}: {summary}")
        m = x[[TRI, "adaaggrl"]].dropna()
        d = (m["adaaggrl"] - m[TRI]).values
        p = wilcoxon_greater(d)
        ok = p < 0.05
        ok_c1 &= ok
        lines.append(f"  C1 {ds}: adaaggrl - tri_all median {np.median(d):+.3f} s, one-sided Wilcoxon over {len(d)} pairs "
                     f"p = {p:.4f} -> " + ("faster" if ok else "not shown faster"))
        for ref in (FLT, "flame"):
            m = x[[TRI, ref]].dropna()
            lr = np.log(m[TRI] / m[ref]).values
            mm, lo, hi = ci(lr, 0.95)
            lines.append(f"  C2 {ds}: tri_all / {ref} = {np.exp(mm):.1f}x (CI95 {np.exp(lo):.1f} to {np.exp(hi):.1f}), "
                         f"geometric mean over {len(lr)} pairs")
        pre = c[(c.dataset == ds) & c.system.isin(["gradf", "fedstrategist"])].groupby("system").pretrain_sec.median()
        lines.append(f"  pretraining {ds}: " + ", ".join(f"{s} {v:.0f} s" for s, v in pre.items()))
    lines.append(f"R4 (C1 on both datasets): {'HOLDS' if ok_c1 else 'DOES NOT HOLD'}")
    return c


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--raw", default="results/f4_learned/raw")
    a.add_argument("--cost", default="results/f4_learned/cost/raw")
    a.add_argument("--out", default="results/f4_learned/analysis")
    a.add_argument("--partial", action="store_true", help="allow missing runs (development only)")
    x = a.parse_args()
    os.makedirs(x.out, exist_ok=True)
    lines: List[str] = []
    grids = {ds: load_grid(x.raw, ds, x.partial) for ds in HORIZONS}
    seeds, cells = accuracy_tests(grids, lines)
    seeds.to_csv(f"{x.out}/per_seed.csv", index=False)
    cells.to_csv(f"{x.out}/per_cell.csv", index=False)
    if os.path.isdir(x.cost):
        cost_tests(x.cost, lines, x.partial).to_csv(f"{x.out}/cost.csv", index=False)
    else:
        lines.append(f"Cost: {x.cost} not found, skipped")
    text = "\n".join(lines)
    print(text)
    with open(f"{x.out}/results.txt", "w") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
